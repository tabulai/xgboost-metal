#include "metalgb/engine.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cstring>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <type_traits>

namespace metalgb {
void require(bool condition, std::string const& message) {
  if (!condition) throw std::invalid_argument(message);
}
std::size_t checked_product(std::size_t a, std::size_t b) {
  if (b && a > std::numeric_limits<std::size_t>::max() / b) throw std::overflow_error("Array size overflow.");
  return a * b;
}
Json parse_json(std::string_view text, bool ieee_numbers) {
  // Ordinary JSON (including most saved models) can be parsed in place.
  // Reserve the token-position callback for bare IEEE values and strings
  // that could be confused with them.
  if (text.empty()) return Json::object();
  if (text.find("NaN") == std::string_view::npos && text.find("Infinity") == std::string_view::npos)
    return Json::parse(text);
  // Python's json encoder emits these IEEE values for missing-data options.
  std::string clean;
  std::vector<std::uint8_t> string_kinds;
  std::size_t start = 0;
  for (std::size_t i = 0; i < text.size(); ++i) {
    char c = text[i];
    if (c == '"') {
      if (ieee_numbers) string_kinds.push_back(0);
      while (++i < text.size()) {
        if (text[i] == '"') break;
        if (text[i] == '\\') ++i;
      }
      continue;
    }
    std::uint8_t kind;
    if (c == 'N' && text.substr(i, 3) == "NaN") kind = 1;
    else if (c == '-' && text.substr(i, 9) == "-Infinity") kind = 2;
    else if (c == 'I' && text.substr(i, 8) == "Infinity") kind = 3;
    else continue;
    // Only copy text when an unquoted token actually needs replacing.
    if (!start) clean.reserve(text.size());
    clean.append(text.substr(start, i - start));
    if (ieee_numbers) string_kinds.push_back(kind);
    if (kind == 1) clean += ieee_numbers ? "\"NaN\"" : "null";
    else clean += kind == 2 ? "\"-Infinity\"" : "\"Infinity\"";
    i += kind == 1 ? 2 : kind == 2 ? 8 : 7;
    start = i + 1;
  }
  if (!start) return Json::parse(text);
  clean.append(text.substr(start));
  if (!ieee_numbers) return Json::parse(clean);
  // Token positions distinguish bare IEEE numbers from ordinary string
  // attributes, including strings whose contents are themselves Infinity.
  std::size_t string_index = 0;
  return Json::parse(clean, [&](int, Json::parse_event_t event, Json& value) {
    if (event == Json::parse_event_t::key || (event == Json::parse_event_t::value && value.is_string())) {
      auto kind = string_kinds.at(string_index++);
      if (kind == 1) value = std::numeric_limits<double>::quiet_NaN();
      else if (kind == 2) value = -std::numeric_limits<double>::infinity();
      else if (kind == 3) value = std::numeric_limits<double>::infinity();
    }
    return true;
  });
}
namespace {
bool has_nonfinite_json(Json const& value) {
  if (value.is_number_float()) return !std::isfinite(value.get<double>());
  if (value.is_structured())
    for (auto const& child : value) if (has_nonfinite_json(child)) return true;
  return false;
}
void write_json_ieee(Json const& value, std::string& output, int indent, std::size_t depth) {
  auto newline = [&](std::size_t level) {
    if (indent >= 0) { output += '\n'; output.append(level * static_cast<std::size_t>(indent), ' '); }
  };
  if (value.is_structured()) {
    // A missing-only split can have an infinite threshold. Keep the
    // ordinary serializer for the other trees and their numeric arrays.
    if (indent < 0 && !has_nonfinite_json(value)) {
      output += value.dump();
      return;
    }
    bool object = value.is_object(), first = true;
    output += object ? '{' : '[';
    for (auto item = value.cbegin(); item != value.cend(); ++item) {
      if (!first) output += ',';
      first = false; newline(depth + 1);
      if (object) { output += Json(item.key()).dump(); output += indent >= 0 ? ": " : ":"; }
      write_json_ieee(item.value(), output, indent, depth + 1);
    }
    if (!value.empty()) newline(depth);
    output += object ? '}' : ']';
  } else if (value.is_number_float() && !std::isfinite(value.get<double>())) {
    double number = value.get<double>();
    if (std::isnan(number)) output += "NaN";
    else {
      if (std::signbit(number)) output += '-';
      output += "Infinity";
    }
  } else output += value.dump();
}
}
std::string dump_json(Json const& value, int indent) {
  if (!has_nonfinite_json(value)) return value.dump(indent);
  std::string output;
  write_json_ieee(value, output, indent, 0);
  return output;
}
float missing_value(Json const& config) {
  if (!config.contains("missing") || config["missing"].is_null()) return kNaN;
  if (config["missing"].is_string()) return std::stof(config["missing"].get<std::string>());
  return config["missing"].get<float>();
}
Array::Array(Json const& a) {
  require(a.is_object(), "Expected an array-interface object.");
  require(!a.contains("stream"), "CUDA pointers cannot be consumed by the Apple Metal backend.");
  shape = a.at("shape").get<std::vector<std::size_t>>();
  require(!shape.empty() && shape.size() <= 2, "Expected a one- or two-dimensional array.");
  type = a.at("typestr").get<std::string>();
  require(type.size() >= 3 && type[0] != '>', "Expected a native little-endian numeric dtype.");
  pointer = a.at("data").at(0).get<std::uintptr_t>();
  width = std::stoul(type.substr(2));
  require(width == 1 || width == 2 || width == 4 || width == 8, "Unsupported numeric dtype: " + type);
  require(type[1] == 'f' || type[1] == 'i' || type[1] == 'u' || type[1] == 'b' || type[1] == 't', "Unsupported numeric dtype: " + type);
  if (a.contains("strides") && !a["strides"].is_null()) strides = a["strides"].get<std::vector<std::ptrdiff_t>>();
  else {
    strides.resize(shape.size());
    std::size_t stride = width;
    for (std::size_t i = shape.size(); i-- > 0;) { strides[i] = static_cast<std::ptrdiff_t>(stride); stride = checked_product(stride, shape[i]); }
  }
  require(strides.size() == shape.size(), "Invalid array strides.");
  require(pointer != 0 || size() == 0, "Null data pointer for a nonempty array.");
  if (a.contains("mask") && !a["mask"].is_null()) {
    mask = a["mask"];
    mask_pointer_ = mask.at("data").at(0).get<std::uintptr_t>();
    auto mask_type = mask.at("typestr").get<std::string>();
    require(mask_type.size() >= 3, "Invalid validity-mask dtype.");
    mask_bits_ = mask_type[1] == 't';
    require(mask_pointer_ != 0 || size() == 0, "Null validity mask for a nonempty array.");
  }
}
namespace {
std::size_t ingest_dtype_width(u32 code) {
  switch (code) {
    case kIngestI8: case kIngestU8: case kIngestBool: return 1;
    case kIngestF16: case kIngestBF16: case kIngestI16: case kIngestU16: return 2;
    case kIngestF32: case kIngestI32: case kIngestU32: return 4;
    case kIngestF64: case kIngestI64: case kIngestU64: return 8;
    case kIngestBoolBits: return 0;
    default: throw std::invalid_argument("Unsupported buffer dtype code.");
  }
}
std::string ingest_dtype_typestr(u32 code) {
  switch (code) {
    case kIngestF32: return "<f4";
    case kIngestF64: return "<f8";
    case kIngestF16: return "<f2";
    case kIngestI8: return "|i1";
    case kIngestI16: return "<i2";
    case kIngestI32: return "<i4";
    case kIngestI64: return "<i8";
    case kIngestU8: return "|u1";
    case kIngestU16: return "<u2";
    case kIngestU32: return "<u4";
    case kIngestU64: return "<u8";
    case kIngestBool: return "|b1";
    default: throw std::invalid_argument("Unsupported metadata buffer dtype code.");
  }
}
struct IngestSource {
  Buffer data, mask;
  IngestParams params;
};

IngestSource bind_ingest(IngestColumnSpec const& spec, u32 dst_col_offset, u32 dst_cols,
                          float missing, bool* any_zero_copied, std::span<Buffer const> recent) {
  require(spec.data_ptr != 0, "Null data pointer for a nonempty array.");
  IngestParams p{};
  p.rows = spec.rows;
  p.cols = spec.cols;
  p.dtype_code = spec.dtype_code;
  p.mask_mode = spec.mask_mode;
  p.stride_r = spec.stride_r;
  p.stride_c = spec.stride_c;
  p.missing = missing;
  p.dst_col_offset = dst_col_offset;
  p.dst_cols = dst_cols;
  auto blocks = div_up(div_up(checked_product(spec.rows, spec.cols), 4), 256);
  p.block_stride = static_cast<u32>(std::min<std::size_t>(blocks, 65535));

  Buffer src_buf;
  bool zc = false;
  auto view = [&](std::uintptr_t addr, std::size_t bytes, std::size_t& offset) {
    // Mixed frames often retain many strided columns from one allocation.
    // Reuse a page-rounded mapping only if it covers the full span. Bound
    // the search even for frames with thousands of independent arrays.
    if (any_zero_copied && *any_zero_copied) {
      for (auto const& buf : recent.last(std::min<std::size_t>(8, recent.size()))) {
        auto base = reinterpret_cast<std::uintptr_t>(buf.data());
        if (addr >= base && bytes <= buf.size() && addr - base <= buf.size() - bytes) {
          offset = addr - base;
          return buf;
        }
      }
    }
    return Buffer::view_subrange_readonly(reinterpret_cast<void const*>(addr), bytes,
                                          offset, &zc, spec.prefer_zero_copy);
  };
  if (spec.dtype_code == kIngestBoolBits) {
    i64 first_bit = spec.data_bit_offset;
    i64 last_bit = first_bit + static_cast<i64>(spec.rows) - 1;
    require(first_bit >= 0, "Invalid negative bit offset.");
    auto low_addr = spec.data_ptr + static_cast<std::size_t>(first_bit / 8);
    auto span_bytes = static_cast<std::size_t>((last_bit / 8) - (first_bit / 8) + 1);
    std::size_t sub_off = 0;
    src_buf = view(low_addr, span_bytes, sub_off);
    p.data_offset = static_cast<i64>(sub_off) * 8 + (first_bit % 8);
  } else {
    auto elem_width = ingest_dtype_width(spec.dtype_code);
    i64 max_r = static_cast<i64>(spec.rows - 1) * spec.stride_r;
    i64 max_c = static_cast<i64>(spec.cols - 1) * spec.stride_c;
    i64 min_rel = std::min<i64>(0, max_r) + std::min<i64>(0, max_c);
    i64 max_rel = std::max<i64>(0, max_r) + std::max<i64>(0, max_c) + static_cast<i64>(elem_width);
    auto low_addr = static_cast<std::uintptr_t>(static_cast<std::intptr_t>(spec.data_ptr) + min_rel);
    auto span_bytes = static_cast<std::size_t>(max_rel - min_rel);
    std::size_t sub_off = 0;
    src_buf = view(low_addr, span_bytes, sub_off);
    p.data_offset = static_cast<i64>(sub_off) - min_rel;
  }
  if (any_zero_copied && zc) *any_zero_copied = true;

  Buffer mask_buf = src_buf;
  if (spec.mask_mode != kIngestMaskNone) {
    require(spec.mask_ptr != 0, "Null validity mask for a nonempty array.");
    std::size_t m_off = 0;
    if (spec.mask_mode == kIngestMaskValidBits) {
      i64 first_bit = spec.mask_bit_offset;
      i64 last_bit = first_bit + static_cast<i64>(spec.rows) - 1;
      require(first_bit >= 0, "Invalid negative mask bit offset.");
      auto m_low = spec.mask_ptr + static_cast<std::size_t>(first_bit / 8);
      auto m_span = static_cast<std::size_t>((last_bit / 8) - (first_bit / 8) + 1);
      mask_buf = Buffer::view_subrange_readonly(reinterpret_cast<void const*>(m_low), m_span, m_off);
      p.mask_bit_offset = static_cast<i64>(m_off) * 8 + (first_bit % 8);
    } else {
      require(spec.mask_bit_offset >= 0, "Invalid negative mask offset.");
      auto m_low = spec.mask_ptr + static_cast<std::size_t>(spec.mask_bit_offset);
      mask_buf = Buffer::view_subrange_readonly(reinterpret_cast<void const*>(m_low), spec.rows, m_off);
      p.mask_bit_offset = static_cast<i64>(m_off);
    }
  }
  return {std::move(src_buf), std::move(mask_buf), p};
}

void encode_ingest_spec(Command& cmd, IngestColumnSpec const& spec, u32 dst_col_offset, u32 dst_cols,
                        float missing, Buffer const& dst, Buffer const& invalid,
                        std::vector<Buffer>& keepalive, bool* any_zero_copied) {
  if (!spec.rows || !spec.cols) return;
  auto [src_buf, mask_buf, p] = bind_ingest(spec, dst_col_offset, dst_cols, missing, any_zero_copied, keepalive);
  keepalive.push_back(src_buf);
  auto total = checked_product(spec.rows, spec.cols);
  if (spec.mask_mode == kIngestMaskNone && dst_col_offset == 0 && dst_cols == spec.cols && p.data_offset >= 0) {
    auto width = static_cast<i64>(ingest_dtype_width(spec.dtype_code));
    bool contiguous = (spec.cols == 1 || spec.stride_c == width) &&
                      (spec.rows == 1 || spec.stride_r == spec.cols * width);
    if (width && contiguous && p.data_offset % width == 0) {
      p.stride_c = width;  // A singleton column may have an arbitrary stride.
      bool wide = spec.dtype_code == kIngestF64;
      auto vec_blocks = div_up(div_up(total, wide ? 2 : 4), 256);
      p.block_stride = static_cast<u32>(std::min<std::size_t>(vec_blocks, 65535));
      cmd.dispatch(wide ? "ingest_contiguous_f64" : "ingest_contiguous", {src_buf, dst, invalid}, p,
                   {p.block_stride, div_up(vec_blocks, p.block_stride), 1});
      return;
    }
    if ((spec.dtype_code == kIngestF32 || spec.dtype_code == kIngestF64) && spec.rows > 1 && spec.cols > 1 &&
        spec.stride_r == width && spec.stride_c == spec.rows * width && p.data_offset % width == 0) {
      auto tile_blocks = checked_product(div_up(spec.rows, 32), div_up(spec.cols, 32));
      p.block_stride = static_cast<u32>(std::min<std::size_t>(tile_blocks, 65535));
      cmd.dispatch(width == 8 ? "ingest_transpose_f64" : "ingest_transpose_f32", {src_buf, dst, invalid}, p,
                   {p.block_stride, div_up(tile_blocks, p.block_stride), 1}, {32, 8, 1});
      return;
    }
  }

  if (spec.mask_mode != kIngestMaskNone) keepalive.push_back(mask_buf);
  auto blocks = div_up(div_up(total, 4), 256);
  cmd.dispatch("ingest_strided_typed", {src_buf, mask_buf, dst, invalid}, p,
               {p.block_stride, div_up(blocks, p.block_stride), 1});
}
}
Array::Array(IngestColumnSpec const& spec) {
  pointer = spec.data_ptr;
  type = ingest_dtype_typestr(spec.dtype_code);
  width = ingest_dtype_width(spec.dtype_code);
  // Preserve zero-column tensors: collapsing them would invent values.
  if (spec.cols != 1) {
    shape = {spec.rows, spec.cols};
    strides = {static_cast<std::ptrdiff_t>(spec.stride_r), static_cast<std::ptrdiff_t>(spec.stride_c)};
  } else {
    shape = {spec.rows};
    strides = {static_cast<std::ptrdiff_t>(spec.stride_r)};
  }
  require(pointer != 0 || size() == 0, "Null data pointer for a nonempty array.");
  if (spec.mask_mode != kIngestMaskNone) {
    require(spec.mask_mode != kIngestMaskInvalidBytes, "Masked array is not supported.");
    require(spec.mask_bit_offset >= 0, "Invalid negative mask offset.");
    mask_pointer_ = spec.mask_ptr;
    mask_bit_offset_ = static_cast<std::size_t>(spec.mask_bit_offset);
    mask_bits_ = spec.mask_mode == kIngestMaskValidBits;
    require(mask_pointer_ != 0 || size() == 0, "Null validity mask for a nonempty array.");
  }
}
IngestColumnSpec Array::to_ingest_spec() const {
  IngestColumnSpec spec;
  spec.data_ptr = pointer;
  spec.rows = static_cast<u32>(shape[0]);
  spec.cols = static_cast<u32>(shape.size() == 2 ? shape[1] : 1);
  spec.stride_r = static_cast<i64>(strides[0]);
  spec.stride_c = static_cast<i64>(shape.size() == 2 ? strides[1] : 0);
  switch (type[1]) {
    case 'f':
      spec.dtype_code = width == 2 ? kIngestF16 : width == 4 ? kIngestF32 : kIngestF64;
      break;
    case 'i':
      spec.dtype_code = width == 1 ? kIngestI8 : width == 2 ? kIngestI16 : width == 4 ? kIngestI32 : kIngestI64;
      break;
    case 'u': case 'b': case 't':
      spec.dtype_code = width == 1 ? kIngestU8 : width == 2 ? kIngestU16 : width == 4 ? kIngestU32 : kIngestU64;
      break;
    default:
      throw std::invalid_argument("Unsupported array dtype: " + type);
  }
  if (mask_pointer_) {
    spec.mask_ptr = mask_pointer_;
    spec.mask_mode = mask_bits_ ? kIngestMaskValidBits : kIngestMaskValidBytes;
  }
  return spec;
}
std::size_t Array::size() const {
  std::size_t n = 1;
  for (auto dim : shape) n = checked_product(n, dim);
  return n;
}
namespace {
template<class T> T read_scalar(std::byte const* p) { T value; std::memcpy(&value, p, sizeof(T)); return value; }
template<class T, class Convert>
void convert_array(Array const& array, std::span<float> out, Convert convert) {
  if (out.empty()) return;
  auto source = reinterpret_cast<std::byte const*>(array.pointer);
  std::size_t columns = array.shape.size() == 2 ? array.shape[1] : 1;
  if (array.strides.back() == static_cast<std::ptrdiff_t>(sizeof(T)) &&
      array.strides[0] == static_cast<std::ptrdiff_t>(columns * sizeof(T))) {
    if constexpr (std::is_same_v<T, float>) std::memcpy(out.data(), source, out.size_bytes());
    else for (std::size_t i = 0; i < out.size(); ++i) out[i] = convert(read_scalar<T>(source + i * sizeof(T)));
    return;
  }
  auto column_stride = array.shape.size() == 2 ? array.strides[1] : 0;
  for (std::size_t r = 0; r < array.shape[0]; ++r) {
    auto row = source + static_cast<std::ptrdiff_t>(r) * array.strides[0];
    for (std::size_t c = 0; c < columns; ++c)
      out[r * columns + c] = convert(read_scalar<T>(row + static_cast<std::ptrdiff_t>(c) * column_stride));
  }
}
float half_to_float(std::uint16_t bits) {
  unsigned sign = unsigned(bits & 0x8000) << 16;
  unsigned exponent = (bits >> 10) & 31, fraction = bits & 1023;
  if (exponent == 0) return (bits & 0x8000 ? -1.0f : 1.0f) * std::ldexp(static_cast<float>(fraction), -24);
  if (exponent == 31) return std::bit_cast<float>(sign | 0x7f800000 | (fraction << 13));
  return std::bit_cast<float>(sign | ((exponent + 112) << 23) | (fraction << 13));
}
}
bool Array::valid(std::size_t row) const {
  if (!mask_pointer_) return true;
  auto values = reinterpret_cast<std::uint8_t const*>(mask_pointer_);
  auto idx = row + mask_bit_offset_;
  return mask_bits_ ? (values[idx / 8] & (1u << (idx % 8))) != 0 : values[idx] != 0;
}
double Array::at(std::size_t row, std::size_t column) const {
  if (!valid(row)) return kNaN;
  auto p = reinterpret_cast<std::byte const*>(pointer) + static_cast<std::ptrdiff_t>(row) * strides[0];
  if (shape.size() == 2) p += static_cast<std::ptrdiff_t>(column) * strides[1];
  switch (type[1]) {
    case 'f':
      if (width == 4) return read_scalar<float>(p);
      if (width == 8) return read_scalar<double>(p);
      if (width == 2) return half_to_float(read_scalar<std::uint16_t>(p));
      break;
    case 'i':
      if (width == 1) return read_scalar<std::int8_t>(p);
      if (width == 2) return read_scalar<std::int16_t>(p);
      if (width == 4) return read_scalar<std::int32_t>(p);
      if (width == 8) return static_cast<double>(read_scalar<std::int64_t>(p));
      break;
    case 'u': case 'b': case 't':
      if (width == 1) return read_scalar<std::uint8_t>(p);
      if (width == 2) return read_scalar<std::uint16_t>(p);
      if (width == 4) return read_scalar<std::uint32_t>(p);
      if (width == 8) return static_cast<double>(read_scalar<std::uint64_t>(p));
  }
  throw std::invalid_argument("Unsupported array dtype: " + type);
}
std::vector<float> Array::floats() const {
  std::vector<float> values(size());
  copy_floats(values);
  return values;
}
void Array::copy_floats(std::span<float> out) const {
  require(out.size() == size(), "Array destination has an incompatible shape.");
  if (out.empty()) return;
  auto copy = [&]<class T>() { convert_array<T>(*this, out, [](T value) { return static_cast<float>(value); }); };
  switch (type[1]) {
    case 'f':
      if (width == 2) convert_array<std::uint16_t>(*this, out, half_to_float);
      else if (width == 4) copy.template operator()<float>();
      else if (width == 8) copy.template operator()<double>();
      else throw std::invalid_argument("Unsupported array dtype: " + type);
      break;
    case 'i':
      if (width == 1) copy.template operator()<std::int8_t>();
      if (width == 2) copy.template operator()<std::int16_t>();
      if (width == 4) copy.template operator()<std::int32_t>();
      if (width == 8) copy.template operator()<std::int64_t>();
      break;
    case 'u': case 'b': case 't':
      if (width == 1) copy.template operator()<std::uint8_t>();
      if (width == 2) copy.template operator()<std::uint16_t>();
      if (width == 4) copy.template operator()<std::uint32_t>();
      if (width == 8) copy.template operator()<std::uint64_t>();
      break;
  }
  if (mask_pointer_) {
    auto columns = shape.size() == 2 ? shape[1] : 1;
    for (std::size_t row = 0; row < shape[0]; ++row)
      if (!valid(row)) std::fill_n(out.data() + row * columns, columns, kNaN);
  }
}
Json array_interface(void const* pointer, std::vector<std::size_t> shape, std::string type) {
  return {{"data", {reinterpret_cast<std::uintptr_t>(pointer), true}}, {"shape", shape},
          {"strides", nullptr}, {"typestr", type}, {"version", 3}};
}
// Empty metadata arguments only need a valid binding. Each populated field
// gets independent storage before any values are written.
Matrix::Matrix() : data(0), labels(data), weights(data), sketch_weights(data), margins(data) {}
Matrix::Matrix(u32 nr, u32 nc, std::vector<float> values, float missing)
    : Matrix(nr, nc, Buffer(values.data(), values.size() * sizeof(float)), missing) {}
Matrix::Matrix(u32 nr, u32 nc, Buffer values, float missing, bool column_major) : rows(nr), cols(nc), data(std::move(values)) {
  require(data.size() == checked_product(checked_product(rows, cols), sizeof(float)), "Data shape does not match its storage.");
  auto blocks = column_major ? checked_product(div_up(rows, 32), div_up(cols, 32)) : div_up(data.size() / sizeof(float), 256);
  auto block_stride = static_cast<u32>(std::min<std::size_t>(blocks, 65535));
  if (blocks) {
    NormalizeParams p{rows, cols, missing, block_stride};
    Buffer invalid(sizeof(u32)); invalid.zero();
    Command normalize("normalize and validate input");
    if (column_major) {
      auto columns = data;
      data = Buffer(columns.size());
      normalize.dispatch("transpose_columns", {columns, data, invalid}, p,
                         {block_stride, div_up(blocks, block_stride), 1}, {32, 8, 1});
    } else normalize.dispatch("normalize_data", {data, invalid}, p,
                              {block_stride, div_up(blocks, block_stride), 1});
    normalize.wait();
    require(!invalid.as<u32>()[0], "Input data contains infinity or a value too large for float32.");
  }
  refresh_metadata();
}
double DenseIngest::wait() {
  auto seconds = command.wait();
  require(!invalid.as<u32>()[0], "Input data contains infinity or a value too large for float32.");
  return seconds;
}

// For a small contiguous float matrix, copying directly between shared
// buffers can finish before a separate GPU validation command returns.
// Keep all input paths independent of later changes to the source.
static Buffer copy_small_f32(IngestColumnSpec const& spec, std::size_t count, float missing,
                             bool& zero_copied) {
  require(spec.data_ptr, "Null data pointer for a nonempty array.");
  std::size_t offset = 0;
  auto bytes = count * sizeof(float);
  auto src = Buffer::view_subrange_readonly(reinterpret_cast<void const*>(spec.data_ptr),
                                            bytes, offset, &zero_copied, spec.prefer_zero_copy);
  // A staged buffer already holds a private copy of exactly these bytes.
  auto dst = zero_copied ? Buffer::for_overwrite(bytes) : src;
  auto in = src.as<std::byte>() + offset;
  auto out = dst.as<u32>();
  u32 min_difference = UINT32_MAX;
  auto validate = [&](auto normalize) {
    for (std::size_t i = 0; i < count; ++i) {
      // The NumPy buffer may begin at an unaligned byte offset.
      u32 bits;
      std::memcpy(&bits, in + i * sizeof(bits), sizeof(bits));
      bits = normalize(bits);
      // Discard the sign. Only infinities match, so a zero in the
      // vector minimum flags either sign without a per-lane branch.
      min_difference = std::min(min_difference, (bits << 1) ^ 0xff000000u);
      out[i] = bits;
    }
  };
  auto absent = std::bit_cast<u32>(missing);
  constexpr auto nan = std::bit_cast<u32>(kNaN);
  if (std::isnan(missing)) validate([](u32 bits) { return bits; });
  else if (!(absent & 0x7fffffffu)) validate([](u32 bits) { return (bits & 0x7fffffffu) ? bits : nan; });
  else validate([=](u32 bits) { return bits == absent ? nan : bits; });
  require(min_difference != 0, "Input data contains infinity or a value too large for float32.");
  return dst;
}
std::shared_ptr<Matrix> Matrix::from_ingest_2d(IngestColumnSpec const& spec, float missing,
                                               DenseIngest* pending) {
  auto result = std::make_shared<Matrix>();
  result->rows = spec.rows;
  result->cols = spec.cols;
  auto total = checked_product(spec.rows, spec.cols);
  // Explicit sentinels require a comparison and replacement per value.
  // The GPU overtakes the host copy earlier in that case. A pending
  // in-place prediction can already share the conversion's submission.
  auto copy_limit = (std::isnan(missing) ? 18u : 8u) << 20;
  if (!pending && total && total <= copy_limit / sizeof(float) && spec.dtype_code == kIngestF32 &&
      spec.mask_mode == kIngestMaskNone && (spec.cols == 1 || spec.stride_c == sizeof(float)) &&
      (spec.rows == 1 || spec.stride_r == static_cast<i64>(spec.cols * sizeof(float)))) {
    result->data = copy_small_f32(spec, total, missing, result->was_zero_copied);
    result->refresh_metadata();
    return result;
  }
  result->data = Buffer::for_overwrite(checked_product(total, sizeof(float)));
  if (total) {
    std::optional<DenseIngest> owned;
    auto& ingest = pending ? *pending : owned.emplace();
    encode_ingest_spec(ingest.command, spec, 0, spec.cols, missing, result->data, ingest.invalid,
                       ingest.keepalive, &result->was_zero_copied);
    if (!pending) ingest.wait();
  }
  // A pending input is transient and only used for in-place prediction.
  result->refresh_metadata(pending ? "base_margin" : "");
  return result;
}
std::shared_ptr<Matrix> Matrix::from_ingest_columns(std::span<IngestColumnSpec const> columns,
                                                    u32 rows, float missing, DenseIngest* pending) {
  require(!columns.empty(), "Expected at least one feature column.");
  require(columns.size() <= UINT32_MAX, "Columnar input exceeds dimension limits.");
  auto nc = static_cast<u32>(columns.size());
  auto const& first = columns.front();
  // Interleaved, unmasked columns can describe the same row-major array.
  // Bind that span once instead of mapping it once per feature.
  auto width = static_cast<i64>(ingest_dtype_width(first.dtype_code));
  bool interleaved = width && first.data_ptr && first.stride_r == static_cast<i64>(nc) * width;
  for (u32 c = 0; c < nc; ++c) {
    auto const& col = columns[c];
    require(col.rows == rows && col.cols == 1, "All feature columns must have the same length.");
    interleaved = interleaved && col.dtype_code == first.dtype_code && col.mask_mode == kIngestMaskNone &&
                  col.stride_r == first.stride_r && col.prefer_zero_copy == first.prefer_zero_copy &&
                  col.data_ptr == first.data_ptr + std::size_t(c) * width;
  }
  if (interleaved || nc == 1) {
    auto spec = first;
    spec.cols = nc;
    spec.stride_c = width;
    return from_ingest_2d(spec, missing, pending);
  }

  auto result = std::make_shared<Matrix>();
  result->rows = rows;
  result->cols = nc;
  auto total = checked_product(rows, nc);
  result->data = Buffer::for_overwrite(checked_product(total, sizeof(float)));
  if (total) {
    std::optional<DenseIngest> owned;
    auto& ingest = pending ? *pending : owned.emplace();
    ingest.keepalive.reserve(2 * columns.size());
    // Pack four neighboring features per output store, independently
    // decoding each column's dtype, offset, stride and validity mask.
    u32 c = 0;
    for (; nc - c >= 4; c += 4) {
      std::array<IngestParams, 4> params;
      std::array<Buffer, 4> values, masks;
      for (u32 j = 0; j < 4; ++j) {
        auto src = bind_ingest(columns[c + j], c + j, nc, missing, &result->was_zero_copied,
                               ingest.keepalive);
        params[j] = src.params;
        values[j] = std::move(src.data);
        masks[j] = std::move(src.mask);
        ingest.keepalive.push_back(values[j]);
        if (params[j].mask_mode != kIngestMaskNone) ingest.keepalive.push_back(masks[j]);
      }
      ingest.command.dispatch("ingest_columns4",
                              {values[0], values[1], values[2], values[3],
                               masks[0], masks[1], masks[2], masks[3], result->data, ingest.invalid},
                              params, {div_up(rows, 256), 1, 1});
    }
    for (; c < nc; ++c) {
      encode_ingest_spec(ingest.command, columns[c], c, nc, missing, result->data, ingest.invalid,
                         ingest.keepalive, &result->was_zero_copied);
    }
    if (!pending) ingest.wait();
  }
  // A pending input is transient and only used for in-place prediction.
  result->refresh_metadata(pending ? "base_margin" : "");
  return result;
}
std::shared_ptr<Matrix> Matrix::dense(Json const& description, float missing, DenseIngest* pending) {
  Array a(description);
  require(a.shape.size() == 2, "Feature data must be two dimensional.");
  require(a.shape[0] <= UINT32_MAX && a.shape[1] <= UINT32_MAX, "Matrix dimension exceeds the 32-bit row or feature index range.");
  return from_ingest_2d(a.to_ingest_spec(), missing, pending);
}
std::shared_ptr<Matrix> Matrix::columnar(Json const& description, float missing, DenseIngest* pending) {
  Json const& columns = description.is_array() ? description : description.at("columns");
  require(columns.is_array() && !columns.empty(), "Expected at least one feature column.");
  auto const& first = columns[0].is_array() ? columns[0][1] : columns[0];
  auto nr = Array(first).shape[0];
  require(nr <= UINT32_MAX && columns.size() <= UINT32_MAX, "Columnar input exceeds dimension limits.");
  auto nc = static_cast<u32>(columns.size());
  std::vector<Array> arrays;
  arrays.reserve(nc);
  Json categories = Json::array();
  for (u32 c = 0; c < nc; ++c) {
    bool categorical = columns[c].is_array();
    arrays.emplace_back(categorical ? columns[c][1] : columns[c]);
    auto const& a = arrays.back();
    require(a.shape[0] == nr, "All feature columns must have the same length.");
    require(a.shape.size() == 1 || a.shape[1] == 1, "Each column must contain one value per row.");
    categories.push_back(categorical ? category_column(columns[c][0]) : Json(nullptr));
  }
  Json const* ref_cat_ptr = nullptr;
  if (description.is_object() && description.contains("ref_categories") && !description["ref_categories"].is_null()) {
    auto pointer = description["ref_categories"].get<std::uintptr_t>();
    if (pointer) {
      auto const& reference = reinterpret_cast<CategoryStorage const*>(pointer)->columns;
      if (std::any_of(reference.begin(), reference.end(), [](auto const& column) { return !column.is_null(); }))
        ref_cat_ptr = &reference;
    }
  }
  std::vector<IngestColumnSpec> specs;
  specs.reserve(nc);
  for (auto const& array : arrays) {
    auto spec = array.to_ingest_spec();
    spec.cols = 1;
    specs.push_back(spec);
  }
  // With an explicit reference, codes must be translated before we
  // compare to the missing sentinel. Stage raw values, including any
  // infinities, then validate the translated output in the same command.
  std::optional<DenseIngest> staging;
  if (ref_cat_ptr) staging.emplace();
  auto matrix = from_ingest_columns(specs, static_cast<u32>(nr), staging ? kNaN : missing,
                                    staging ? &*staging : pending);
  if (staging) {
    matrix->data = recode_category_input(matrix->data, matrix->rows, nc, categories,
                                         *ref_cat_ptr, missing, staging->command);
    matrix->refresh_metadata();
    categories = *ref_cat_ptr;
  }
  matrix->categories = std::move(categories);
  for (auto const& column : matrix->categories) matrix->feature_types.push_back(column.is_null() ? "q" : "c");
  return matrix;
}
void prefix_sum_u32(Command& command, Buffer const& counts, Buffer const& offsets, u32 n,
                    std::vector<Buffer>& keepalive) {
  if (n == 0) {
    offsets.zero();
    return;
  }
  u32 tiles = static_cast<u32>(div_up(n, 1024));
  Buffer tile_sums(tiles * sizeof(u32));
  command.dispatch("sparse_prefix_tiles", {counts, offsets, tile_sums}, n, {tiles, 1, 1});
  if (tiles > 1) {
    Buffer tile_offsets((tiles + 1) * sizeof(u32));
    prefix_sum_u32(command, tile_sums, tile_offsets, tiles, keepalive);
    command.dispatch("sparse_prefix_add", {offsets, tile_offsets, tile_sums}, n, {tiles, 1, 1});
    keepalive.push_back(std::move(tile_offsets));
  }
  keepalive.push_back(std::move(tile_sums));
}

namespace {
// Temporary input to a synchronous conversion can be borrowed.
// Compressed buffers that may be sorted in place or retained as
// matrix storage always need private copies.
bool borrow_sparse_input(Array const& a, Buffer& dst) {
  if (a.width != 4 || a.pointer % 4 || a.size() < 16384) return false;
  auto const bytes = checked_product(a.size(), a.width);
  std::size_t offset;
  auto input = Buffer::view_subrange_readonly(reinterpret_cast<void const*>(a.pointer), bytes, offset);
  dst = input.subrange(offset, bytes);
  return true;
}

bool extract_u32_array(Array const& arr, Buffer& out, u32 upper_exclusive,
                       bool temporary, std::optional<u32> last = {}) {
  if (arr.shape.size() != 1 || !arr.mask.is_null() || arr.strides.empty() ||
      arr.strides[0] != static_cast<std::ptrdiff_t>(arr.width))
    return false;
  auto n = arr.size();
  auto const* base = reinterpret_cast<std::byte const*>(arr.pointer);
  if (arr.type != "<i4" && arr.type != "<u4" && arr.type != "<i8" && arr.type != "<u8")
    return false;
  auto read = [&](std::size_t i) {
    u64 value = 0;
    std::memcpy(&value, base + i * arr.width, arr.width);
    return value;
  };
  if (last && n && (read(0) || read(n - 1) != *last)) return false;
  if (temporary && borrow_sparse_input(arr, out)) return true;
  out = Buffer::for_overwrite(n * sizeof(u32));
  if (arr.width == 4) {
    if (n) std::memcpy(out.data(), base, out.size());
  } else {
    auto* dst = out.as<u32>();
    for (std::size_t i = 0; i < n; ++i) {
      // Negative signed values exceed the bound when read as unsigned.
      u64 v;
      std::memcpy(&v, base + i * sizeof(v), sizeof(v));
      dst[i] = v >= upper_exclusive ? 0xffffffffu : static_cast<u32>(v);
    }
  }
  return true;
}

bool extract_f32_array(Array const& arr, Buffer& out, bool temporary) {
  if (arr.shape.size() != 1 || !arr.mask.is_null()) return false;
  auto n = arr.size();
  if ((arr.type != "<f4" && arr.type != "<f8") || arr.strides.empty() ||
      arr.strides[0] != static_cast<std::ptrdiff_t>(arr.width))
    return false;
  if (!temporary || !borrow_sparse_input(arr, out)) {
    out = Buffer::for_overwrite(n * sizeof(float));
    arr.copy_floats({out.as<float>(), n});
  }
  return true;
}

// One SIMD group counts or compacts long rows (long columns for CSC).
// Keep a single thread per row for short lists.
std::size_t sparse_row_groups(SparseParams& p) {
  if (p.rows && p.nnz / p.rows >= 64) p.flags |= kSparseParallelRows;
  return div_up(p.rows, p.flags & kSparseParallelRows ? 8 : 256);
}

// The density heuristic may select dense storage for sparse input.
// Unique coordinates can scatter straight to that storage. Dense rows
// then reproduce the sorted CSR export, including stored zeros. Leave
// duplicates, invalid input and unsupported types to the general path.
std::shared_ptr<Matrix> dense_from_sparse(Array const& rows_or_ptr, Array const& indices,
                                         Array const& values, u32 rows, u32 cols,
                                         u32 layout, float missing) {
  auto total = std::uint64_t(rows) * cols;
  if (!total || total > UINT32_MAX || values.size() < 8192 || values.size() > 0x7fffffffu)
    return {};
  auto major = layout == kSparseTranspose ? cols : rows;
  auto minor = layout == kSparseTranspose ? rows : cols;
  auto nnz = static_cast<u32>(values.size());
  bool coo = layout == kSparseCoordinate;
  Buffer ptr, idx, val;
  if (!extract_u32_array(rows_or_ptr, ptr, coo ? rows : nnz + 1u, true,
                         coo ? std::nullopt : std::optional<u32>{nnz}) ||
      !extract_u32_array(indices, idx, minor, true) ||
      !extract_f32_array(values, val, true))
    return {};

  auto dense = Buffer::for_overwrite(total * sizeof(float));
  Buffer invalid(sizeof(u32));
  invalid.zero();
  SparseParams sp{major, minor, nnz, 0, missing, layout, 0, 1};
  auto groups = div_up(coo ? nnz : major, 256);
  if (!coo && nnz / major >= 64) {
    sp.flags |= kSparseParallelRows;
    groups = major;
  }
  Command command("materialize sparse input");
  command.dispatch("sparse_fill_nan", {dense}, total, {div_up(total, 256), 1, 1});
  command.dispatch("sparse_materialize_checked", {ptr, idx, val, invalid, dense}, sp, {groups, 1, 1});
  command.wait();
  if (invalid.as<u32>()[0]) return {};
  auto result = std::make_shared<Matrix>();
  result->rows = rows;
  result->cols = cols;
  result->data = std::move(dense);
  result->refresh_metadata();
  return result;
}

void gpu_transpose_csr_to_csc(u32 rows, u32 cols, u32 nnz,
                              Buffer const& csr_row_ptr, Buffer const& csr_col_idx, Buffer const& csr_val,
                              Buffer& csc_col_ptr, Buffer& csc_row_idx, Buffer& csc_val) {
  csc_col_ptr = Buffer::for_overwrite((static_cast<std::size_t>(cols) + 1) * sizeof(u32));
  csc_row_idx = Buffer::for_overwrite(static_cast<std::size_t>(nnz) * sizeof(u32));
  csc_val = Buffer::for_overwrite(static_cast<std::size_t>(nnz) * sizeof(float));
  if (cols == 0) {
    csc_col_ptr.zero();
    return;
  }
  if (nnz == 0) {
    csc_col_ptr.zero();
    return;
  }
  auto col_counts = Buffer::for_overwrite(static_cast<std::size_t>(cols) * sizeof(u32));
  col_counts.zero();
  auto cursors = Buffer::for_overwrite(static_cast<std::size_t>(cols) * sizeof(u32));
  Buffer max_col_len(sizeof(u32));
  max_col_len.zero();
  SparseParams sp{rows, cols, nnz, 0, kNaN, 0, 0, 1};
  std::vector<Buffer> keepalive;
  Command cmd("CSR to CSC transpose");
  cmd.dispatch("csr_to_csc_counts", {csr_col_idx, col_counts}, sp, {div_up(nnz, 256), 1, 1});
  prefix_sum_u32(cmd, col_counts, csc_col_ptr, cols, keepalive);
  cmd.dispatch("csr_to_csc_init_cursors", {csc_col_ptr, cursors, max_col_len}, cols, {div_up(cols, 256), 1, 1});
  if (rows > 0) {
    if (nnz / rows >= 64) sp.flags |= kSparseParallelRows;
    cmd.dispatch("csr_to_csc_scatter", {csr_row_ptr, csr_col_idx, csr_val, cursors, csc_row_idx, csc_val}, sp,
                 {sp.flags & kSparseParallelRows ? rows : div_up(rows, 256), 1, 1});
  }
  cmd.dispatch("csc_sort_small_columns", {csc_col_ptr, csc_row_idx, csc_val}, cols, {div_up(cols, 8), 1, 1});
  cmd.wait();

  u32 max_len = *max_col_len.as<u32>();
  if (max_len > 32) {
    auto const* col_ptr = csc_col_ptr.as<u32>();
    // Each tile sorts 256 entries, then merges only within its own column.
    // Batch independent columns so a wide CSR needs one dispatch per merge
    // width. Bound the shared scratch by 64 MiB or one very long column.
    u32 capacity = std::min(nnz, std::max(max_len, 8u << 20));
    std::size_t scratch = max_len > 256 ? capacity : 0;
    auto tmp_row = Buffer::for_overwrite(scratch * sizeof(u32));
    auto tmp_val = Buffer::for_overwrite(scratch * sizeof(float));
    Command large_cmd("CSC sort large columns", true);
    std::vector<CscSortTile> tiles;
    u32 used = 0, longest = 0;
    auto submit = [&] {
      if (tiles.empty()) return;
      Buffer tasks(tiles.data(), tiles.size() * sizeof(CscSortTile));
      auto buffers = {csc_row_idx, csc_val, tmp_row, tmp_val, tasks};
      large_cmd.dispatch("csc_sort_blocks_256", buffers, nullptr, 0, {tiles.size(), 1, 1});
      for (std::size_t width = 256; width < longest; width *= 2)
        large_cmd.dispatch("csc_merge_pass", buffers, static_cast<u32>(width), {tiles.size(), 1, 1});
      tiles.clear();
      used = longest = 0;
    };
    for (u32 c = 0; c < cols; ++c) {
      u32 begin = col_ptr[c], len = col_ptr[c + 1] - begin;
      if (len <= 32) continue;
      if (len > capacity - used) submit();
      for (std::size_t offset = 0; offset < len; offset += 256)
        tiles.push_back({begin, len, used, static_cast<u32>(offset)});
      used += len;
      longest = std::max(longest, len);
    }
    submit();
    large_cmd.wait();
  }
}

std::shared_ptr<SparsePage> build_raw_csr_page_with_dups(Array const& indptr, Array const& indices,
                                                         Array const& values, std::size_t nr, std::size_t nc,
                                                         std::size_t dimension, bool csc, float missing) {
  auto page = std::make_shared<SparsePage>();
  page->offsets.resize(nr + 1);
  page->entries.reserve(values.size());
  std::vector<u32> entry_rows;
  if (csc) entry_rows.reserve(values.size());
  for (std::size_t r = 0; r + 1 < indptr.size(); ++r) {
    auto begin = static_cast<std::size_t>(indptr.at(r)), end = static_cast<std::size_t>(indptr.at(r + 1));
    for (std::size_t i = begin; i < end; ++i) {
      auto col = static_cast<std::size_t>(indices.at(i));
      float value = static_cast<float>(values.at(i));
      if (!std::isnan(value) && value != missing) {
        page->entries.push_back({static_cast<u32>(csc ? r : col), value});
        if (csc) { ++page->offsets[col + 1]; entry_rows.push_back(static_cast<u32>(col)); }
      }
    }
    if (!csc) page->offsets[r + 1] = page->entries.size();
  }
  if (csc) {
    std::partial_sum(page->offsets.begin(), page->offsets.end(), page->offsets.begin());
    auto cursor = page->offsets;
    std::vector<SparseEntry> ordered(page->entries.size());
    for (std::size_t i = 0; i < ordered.size(); ++i) ordered[cursor[entry_rows[i]]++] = page->entries[i];
    page->entries = std::move(ordered);
  }
  auto by_feature = [](SparseEntry const& a, SparseEntry const& b) { return a.feature < b.feature; };
  for (std::size_t r = 0; r < nr; ++r) {
    auto begin = page->entries.begin() + page->offsets[r], end = page->entries.begin() + page->offsets[r + 1];
    if (!std::is_sorted(begin, end, by_feature)) std::stable_sort(begin, end, by_feature);
  }
  return page;
}
}  // namespace

std::shared_ptr<Matrix> Matrix::sparse(Json const& ip, Json const& ix, Json const& data,
                                       std::size_t dimension, bool csc, float missing,
                                       int sparse_mode) {
  Array indptr(ip), indices(ix), values(data);
  require(indptr.size() >= 1 && indices.size() == values.size(), "Invalid sparse matrix arrays.");
  std::size_t nr = csc ? dimension : indptr.size() - 1, nc = csc ? indptr.size() - 1 : dimension;
  require(nr <= UINT32_MAX && nc <= UINT32_MAX, "Sparse matrix exceeds dimension limits.");
  auto raw_nnz = values.size();
  bool eligible_sparse = sparse_mode == 1 ||
                         (sparse_mode < 0 && nr > 0 && nc > 0 && raw_nnz <= 0x7fffffffu &&
                          std::uint64_t(nr) * nc >= 16384 && nc >= 16 &&
                          raw_nnz < (std::uint64_t(nr) * nc) / 4);
  if (eligible_sparse && nr > 0 && nc > 0 && raw_nnz <= 0x7fffffffu) {
    u32 major = static_cast<u32>(csc ? nc : nr);
    u32 minor = static_cast<u32>(csc ? nr : nc);
    u32 nnz32 = static_cast<u32>(raw_nnz);
    Buffer in_ptr, in_idx, in_val;
    if (extract_u32_array(indptr, in_ptr, nnz32 + 1u, false, nnz32) &&
        extract_u32_array(indices, in_idx, minor, false) &&
        extract_f32_array(values, in_val, false)) {
      auto row_counts = Buffer::for_overwrite(static_cast<std::size_t>(major) * sizeof(u32));
      auto row_dirty = Buffer::for_overwrite(static_cast<std::size_t>(major));
      Buffer flags(2 * sizeof(u32));
      flags.zero();
      auto out_ptr = Buffer::for_overwrite((static_cast<std::size_t>(major) + 1) * sizeof(u32));
      SparseParams sp{major, minor, nnz32, 0, missing, 0, 0, 1};
      auto row_groups = sparse_row_groups(sp);
      std::vector<Buffer> keepalive;
      {
        Command cmd("canonicalize sparse input counts", true);
        cmd.dispatch("sparse_count_csr", {in_ptr, in_idx, in_val, row_counts, row_dirty, flags}, sp,
                     {row_groups, 1, 1});
        prefix_sum_u32(cmd, row_counts, out_ptr, major, keepalive);
        cmd.wait();
      }
      u32 err = flags.as<u32>()[0];
      require(!(err & 1u), "Invalid sparse indptr.");
      require(!(err & 2u), "Sparse index is out of bounds.");
      require(!(err & 4u), "Input data contains infinity or a value too large.");
      u32 valid_nnz = out_ptr.as<u32>()[major];
      Buffer out_idx, out_val;
      bool had_dups = false;
      bool compact = valid_nnz != nnz32;
      bool sort = flags.as<u32>()[1] != 0;
      if (compact) {
        out_idx = Buffer::for_overwrite(static_cast<std::size_t>(valid_nnz) * sizeof(u32));
        out_val = Buffer::for_overwrite(static_cast<std::size_t>(valid_nnz) * sizeof(float));
      } else {
        // Extraction already made private copies. If no value was dropped,
        // the prefix is unchanged and unsorted rows can be fixed in place.
        out_idx = std::move(in_idx);
        out_val = std::move(in_val);
      }
      if (valid_nnz && (compact || sort)) {
        Buffer has_dups(sizeof(u32));
        has_dups.zero();
        Buffer orig_pos, new_counts;
        Command cmd("compact sparse input");
        if (compact)
          cmd.dispatch("sparse_compact_csr", {in_ptr, in_idx, in_val, out_ptr, out_idx, out_val}, sp,
                       {row_groups, 1, 1});
        if (sort) {
          orig_pos = Buffer(static_cast<std::size_t>(valid_nnz) * sizeof(u32));
          new_counts = Buffer(static_cast<std::size_t>(major) * sizeof(u32));
          cmd.dispatch("sparse_sort_dedup_rows",
                       {out_ptr, row_dirty, out_idx, out_val, orig_pos, new_counts, has_dups}, sp,
                       {div_up(major, 256), 1, 1});
        }
        cmd.wait();
        if (sort && *has_dups.as<u32>() != 0) {
          had_dups = true;
          Buffer dedup_ptr((static_cast<std::size_t>(major) + 1) * sizeof(u32));
          std::vector<Buffer> keep2;
          {
            Command pcmd("deduplicate sparse offsets");
            prefix_sum_u32(pcmd, new_counts, dedup_ptr, major, keep2);
            pcmd.wait();
          }
          u32 dedup_nnz = dedup_ptr.as<u32>()[major];
          Buffer dedup_idx(static_cast<std::size_t>(dedup_nnz) * sizeof(u32));
          Buffer dedup_val(static_cast<std::size_t>(dedup_nnz) * sizeof(float));
          if (dedup_nnz > 0) {
            Command rcmd("recompact deduplicated sparse");
            rcmd.dispatch("sparse_recompact_csr", {out_ptr, out_idx, out_val, dedup_ptr, dedup_idx, dedup_val}, sp,
                          {div_up(major, 256), 1, 1});
            rcmd.wait();
          }
          out_ptr = std::move(dedup_ptr);
          out_idx = std::move(dedup_idx);
          out_val = std::move(dedup_val);
          valid_nnz = dedup_nnz;
        }
      }

      auto storage = std::make_shared<SparseStorage>();
      storage->nnz = valid_nnz;
      if (!csc) {
        storage->csr_row_ptr = std::move(out_ptr);
        storage->csr_col_idx = std::move(out_idx);
        storage->csr_val = std::move(out_val);
      } else {
        storage->csc_col_ptr = std::move(out_ptr);
        storage->csc_row_idx = std::move(out_idx);
        storage->csc_val = std::move(out_val);
        gpu_transpose_csr_to_csc(major, minor, valid_nnz,
                                 storage->csc_col_ptr, storage->csc_row_idx, storage->csc_val,
                                 storage->csr_row_ptr, storage->csr_col_idx, storage->csr_val);
      }
      auto result = std::make_shared<Matrix>();
      result->data = {};
      result->rows = static_cast<u32>(nr);
      result->cols = static_cast<u32>(nc);
      result->sparse_ = std::move(storage);
      if (had_dups) {
        result->sparse_page = build_raw_csr_page_with_dups(indptr, indices, values, nr, nc, dimension, csc, missing);
      }
      result->refresh_metadata();
      return result;
    }
  }

  if (!eligible_sparse) {
    if (auto result = dense_from_sparse(indptr, indices, values, nr, nc, csc ? kSparseTranspose : 0u, missing))
      return result;
  }
  std::vector<float> dense(checked_product(nr, nc), kNaN);
  auto page = std::make_shared<SparsePage>();
  page->offsets.resize(nr + 1);
  page->entries.reserve(values.size());
  std::vector<u32> entry_rows;
  if (csc) entry_rows.reserve(values.size());
  require(indptr.at(0) == 0 && indptr.at(indptr.size() - 1) == static_cast<double>(values.size()), "Invalid sparse indptr endpoints.");
  for (std::size_t r = 0; r + 1 < indptr.size(); ++r) {
    double begin = indptr.at(r), end = indptr.at(r + 1);
    require(begin <= end && begin >= 0 && end <= values.size() &&
            std::floor(begin) == begin && std::floor(end) == end, "Invalid sparse indptr.");
    for (std::size_t i = static_cast<std::size_t>(begin); i < static_cast<std::size_t>(end); ++i) {
      double col = indices.at(i);
      require(col >= 0 && col < dimension && std::floor(col) == col, "Sparse index is out of bounds.");
      auto dst = csc ? static_cast<std::size_t>(col) * nc + r : r * nc + static_cast<std::size_t>(col);
      float value = static_cast<float>(values.at(i));
      if (!std::isnan(value) && value != missing) {
        dense[dst] = value;
        page->entries.push_back({static_cast<u32>(csc ? r : col), value});
        if (csc) { ++page->offsets[static_cast<std::size_t>(col) + 1]; entry_rows.push_back(col); }
      }
    }
    if (!csc) page->offsets[r + 1] = page->entries.size();
  }
  if (csc) {
    std::partial_sum(page->offsets.begin(), page->offsets.end(), page->offsets.begin());
    auto cursor = page->offsets;
    std::vector<SparseEntry> ordered(page->entries.size());
    for (std::size_t i = 0; i < ordered.size(); ++i) ordered[cursor[entry_rows[i]]++] = page->entries[i];
    page->entries = std::move(ordered);
  }
  auto by_feature = [](SparseEntry const& a, SparseEntry const& b) { return a.feature < b.feature; };
  for (std::size_t r = 0; r < nr; ++r) {
    auto begin = page->entries.begin() + page->offsets[r], end = page->entries.begin() + page->offsets[r + 1];
    if (!std::is_sorted(begin, end, by_feature)) std::stable_sort(begin, end, by_feature);
  }
  auto result = std::make_shared<Matrix>(nr, nc, std::move(dense), missing);
  result->sparse_page = std::move(page);
  return result;
}

std::shared_ptr<Matrix> Matrix::from_coo(Json const& row_desc, Json const& col_desc, Json const& val_desc,
                                         std::size_t nr, std::size_t nc, float missing, int sparse_mode) {
  Array row_arr(row_desc), col_arr(col_desc), val_arr(val_desc);
  require(row_arr.size() == col_arr.size() && row_arr.size() == val_arr.size(), "Invalid COO sparse matrix arrays.");
  require(nr <= UINT32_MAX && nc <= UINT32_MAX, "Sparse matrix exceeds dimension limits.");
  auto raw_nnz = val_arr.size();
  bool eligible_sparse = sparse_mode == 1 ||
                         (sparse_mode < 0 && nr > 0 && nc > 0 && raw_nnz <= 0x7fffffffu &&
                          std::uint64_t(nr) * nc >= 16384 && nc >= 16 &&
                          raw_nnz < (std::uint64_t(nr) * nc) / 4);
  if (eligible_sparse && nr > 0 && nc > 0 && raw_nnz <= 0x7fffffffu) {
    u32 rows32 = static_cast<u32>(nr), cols32 = static_cast<u32>(nc), nnz32 = static_cast<u32>(raw_nnz);
    Buffer coo_r, coo_c, coo_v;
    if (extract_u32_array(row_arr, coo_r, rows32, true) &&
        extract_u32_array(col_arr, coo_c, cols32, true) &&
        extract_f32_array(val_arr, coo_v, true)) {
      Buffer row_counts(static_cast<std::size_t>(rows32) * sizeof(u32));
      row_counts.zero();
      Buffer flags(sizeof(u32));
      flags.zero();
      Buffer row_ptr((static_cast<std::size_t>(rows32) + 1) * sizeof(u32));
      SparseParams sp{rows32, cols32, nnz32, 0, missing, 0, 0, 1};
      std::vector<Buffer> keepalive;
      {
        Command cmd("COO row counts", true);
        if (nnz32 > 0)
          cmd.dispatch("sparse_coo_count_rows", {coo_r, coo_c, coo_v, row_counts, flags}, sp,
                       {div_up(nnz32, 256), 1, 1});
        prefix_sum_u32(cmd, row_counts, row_ptr, rows32, keepalive);
        cmd.wait();
      }
      require(!(*flags.as<u32>() & 2u), "Sparse index is out of bounds.");
      u32 valid_nnz = row_ptr.as<u32>()[rows32];
      Buffer csr_col(static_cast<std::size_t>(valid_nnz) * sizeof(u32));
      Buffer csr_val(static_cast<std::size_t>(valid_nnz) * sizeof(float));
      if (valid_nnz > 0) {
        Buffer cursors(row_ptr.data(), static_cast<std::size_t>(rows32) * sizeof(u32));
        Buffer orig_pos(static_cast<std::size_t>(valid_nnz) * sizeof(u32));
        Buffer new_counts(static_cast<std::size_t>(rows32) * sizeof(u32));
        Buffer has_dups(sizeof(u32));
        has_dups.zero();
        Command cmd("COO scatter and canonicalize CSR");
        cmd.dispatch("sparse_coo_scatter_csr", {coo_r, coo_c, coo_v, cursors, csr_col, csr_val, orig_pos}, sp,
                     {div_up(nnz32, 256), 1, 1});
        cmd.dispatch("sparse_coo_sort_dedup_rows", {row_ptr, csr_col, csr_val, orig_pos, new_counts, has_dups}, sp,
                     {div_up(rows32, 256), 1, 1});
        cmd.wait();
        u32 dup_flags = *has_dups.as<u32>();
        require(!(dup_flags & 4u), "Input data contains infinity or a value too large.");
        if (dup_flags & 1u) {
          Buffer dedup_ptr((static_cast<std::size_t>(rows32) + 1) * sizeof(u32));
          std::vector<Buffer> keep2;
          {
            Command pcmd("COO dedup prefix");
            prefix_sum_u32(pcmd, new_counts, dedup_ptr, rows32, keep2);
            pcmd.wait();
          }
          u32 dedup_nnz = dedup_ptr.as<u32>()[rows32];
          Buffer dedup_col(static_cast<std::size_t>(dedup_nnz) * sizeof(u32));
          Buffer dedup_val(static_cast<std::size_t>(dedup_nnz) * sizeof(float));
          if (dedup_nnz > 0) {
            Command rcmd("COO recompact CSR");
            rcmd.dispatch("sparse_recompact_csr", {row_ptr, csr_col, csr_val, dedup_ptr, dedup_col, dedup_val}, sp,
                          {div_up(rows32, 256), 1, 1});
            rcmd.wait();
          }
          row_ptr = std::move(dedup_ptr);
          csr_col = std::move(dedup_col);
          csr_val = std::move(dedup_val);
          valid_nnz = dedup_nnz;
        }
      }
      auto storage = std::make_shared<SparseStorage>();
      storage->nnz = valid_nnz;
      storage->csr_row_ptr = std::move(row_ptr);
      storage->csr_col_idx = std::move(csr_col);
      storage->csr_val = std::move(csr_val);
      auto result = std::make_shared<Matrix>();
      result->data = {};
      result->rows = rows32;
      result->cols = cols32;
      result->sparse_ = std::move(storage);
      result->refresh_metadata();
      return result;
    }
  }
  if (!eligible_sparse) {
    if (auto result = dense_from_sparse(row_arr, col_arr, val_arr, nr, nc, kSparseCoordinate, missing))
      return result;
  }
  // Dense fallback for small / high-density COO inputs (summing duplicate coordinates like COO->CSR).
  std::vector<float> dense(checked_product(nr, nc), kNaN);
  std::vector<std::uint8_t> present(checked_product(nr, nc), 0);
  for (std::size_t i = 0; i < raw_nnz; ++i) {
    double r = row_arr.at(i), c = col_arr.at(i);
    require(r >= 0 && r < nr && std::floor(r) == r && c >= 0 && c < nc && std::floor(c) == c,
            "Sparse index is out of bounds.");
    float v = static_cast<float>(val_arr.at(i));
    auto idx = static_cast<std::size_t>(r) * nc + static_cast<std::size_t>(c);
    if (!present[idx]) {
      dense[idx] = v;
      present[idx] = 1;
    } else {
      dense[idx] += v;
    }
  }
  auto page = std::make_shared<SparsePage>();
  page->offsets.resize(nr + 1, 0);
  for (std::size_t r = 0; r < nr; ++r) {
    for (std::size_t c = 0; c < nc; ++c) {
      auto idx = r * nc + c;
      if (present[idx]) {
        float v = dense[idx];
        if (std::isnan(v) || v == missing) dense[idx] = kNaN;
        else page->entries.push_back({static_cast<u32>(c), v});
      }
    }
    page->offsets[r + 1] = page->entries.size();
  }
  auto result = std::make_shared<Matrix>(nr, nc, std::move(dense), missing);
  result->sparse_page = std::move(page);
  return result;
}

static Buffer scatter_dense(SparseStorage const& csr, Buffer const& values, u32 rows, u32 cols) {
  auto total = static_cast<std::uint64_t>(checked_product(rows, cols));
  auto output = Buffer::for_overwrite(checked_product(total, sizeof(float)));
  if (total) {
    SparseParams sp{rows, cols, csr.nnz, 0, kNaN, 0, 0, 1};
    Command cmd("materialize sparse matrix");
    cmd.dispatch("sparse_fill_nan", {output}, total, {div_up(total, 256), 1, 1});
    if (csr.nnz)
      cmd.dispatch("sparse_scatter_dense", {csr.csr_row_ptr, csr.csr_col_idx, values, output},
                   sp, {div_up(rows, 256), 1, 1});
    cmd.wait();
  }
  return output;
}

Buffer Matrix::dense_data() const {
  if (data || !is_sparse()) return data;
  std::lock_guard lock(recode_mutex_);
  if (!materialized_dense_)
    materialized_dense_ = scatter_dense(*sparse_, sparse_->csr_val, rows, cols);
  return materialized_dense_;
}

void Matrix::ensure_csc() const {
  if (!is_sparse()) return;
  std::lock_guard lock(recode_mutex_);
  if (sparse_->csc_col_ptr) return;
  gpu_transpose_csr_to_csc(rows, cols, sparse_->nnz,
                           sparse_->csr_row_ptr, sparse_->csr_col_idx, sparse_->csr_val,
                           sparse_->csc_col_ptr, sparse_->csc_row_idx, sparse_->csc_val);
}

// The position of each entry in the root histogram is fixed until a
// requantization. The row order within a bin is immaterial: gradients
// are quantized and summed modulo 2^64. Limit the retained index to
// the size of the CSR columns and values, and at most 64 MiB.
CsrRootBins Matrix::csr_root_bins() const {
  if (!sparse_ || !sparse_->csr_bins || rows < 8192 || sparse_->nnz < 32768 || !cols) return {};
  auto size = std::uint64_t(cols) * (std::uint64_t(histogram_bins) + 1);
  // Every additional chunk has a full preceding chunk in its bin.
  auto max_chunks = sparse_->nnz / kCsrRootChunk;
  auto extra = size + 1 + 2 * max_chunks;
  if (extra > sparse_->nnz || extra + sparse_->nnz > (64u << 20) / sizeof(u32)) return {};
  std::lock_guard lock(recode_mutex_);
  auto& index = sparse_->root_bins;
  if (index.offsets) return index;
  // Avoid building an index for a single tree. A second request for
  // the same quantization makes further reuse likely.
  if (!index.seen) {
    index.seen = true;
    return {};
  }

  auto slots = static_cast<u32>(size);
  auto counts = Buffer::for_overwrite(size * sizeof(u32));
  auto offsets = Buffer::for_overwrite((size + 1) * sizeof(u32));
  auto bin_rows = Buffer::for_overwrite(sparse_->nnz * sizeof(u32));
  std::vector<Buffer> keepalive;
  auto chunks = Buffer::for_overwrite(2 * max_chunks * sizeof(u32));
  Buffer chunk_count(sizeof(u32));
  chunk_count.zero();
  Command build("CSR root bins");
  build.zero(counts);
  build.dispatch("csr_root_count", {sparse_->csr_col_idx, sparse_->csr_bins, counts},
                 std::array<u32, 2>{sparse_->nnz, histogram_bins}, {div_up(sparse_->nnz, 256), 1, 1});
  prefix_sum_u32(build, counts, offsets, slots, keepalive);
  build.dispatch("csr_root_plan", {offsets, counts, chunks, chunk_count}, slots, {div_up(slots, 256), 1, 1});
  build.dispatch("csr_root_scatter",
                 {sparse_->csr_row_ptr, sparse_->csr_col_idx, sparse_->csr_bins, counts, bin_rows},
                 std::array<u32, 2>{rows, histogram_bins}, {div_up(rows, 256), 1, 1});
  build.wait();
  index = {std::move(offsets), std::move(bin_rows), std::move(chunks), *chunk_count.as<u32>(), true};
  return index;
}

Buffer Matrix::csr_partition_index() const {
  // For short rows the direct lookup is already cheap. Limit additional
  // storage to a quarter of the CSR column and value arrays and 32 MiB.
  if (!sparse_ || rows < 8192 || sparse_->nnz / rows < 16) return {};
  auto blocks = div_up(cols, 32);
  auto words = checked_product(rows, blocks + div_up(blocks, 4));
  if (words > sparse_->nnz / 2 || words > (32u << 20) / sizeof(u32)) return {};
  std::lock_guard lock(recode_mutex_);
  if (!sparse_->csr_lookup) {
    auto index = Buffer::for_overwrite(words * sizeof(u32));
    Command build("CSR partition index");
    std::array<u32, 2> shape{rows, static_cast<u32>(blocks)};
    build.dispatch("make_csr_lookup", {sparse_->csr_row_ptr, sparse_->csr_col_idx, index},
                   shape, {div_up(rows, 256), 1, 1});
    build.wait();
    sparse_->csr_lookup = std::move(index);
  }
  return sparse_->csr_lookup;
}

void Matrix::ensure_dense_bins() {
  if (bins || !is_sparse() || !max_bin) return;
  bins = Buffer(checked_product(checked_product(rows, cols), histogram_bins <= 65534 ? sizeof(std::uint16_t) : sizeof(u32)));
  if (rows > 0 && cols > 0) {
    SparseParams sp{rows, cols, sparse_->nnz, histogram_bins, kNaN, 0, 0, 1};
    Command cmd("materialize dense bins from sparse");
    cmd.dispatch("sparse_fill_missing_bins", {bins}, sp, {div_up(rows, 256), cols, 1});
    if (sparse_->nnz > 0)
      cmd.dispatch("sparse_scatter_dense_bins",
                   {sparse_->csr_row_ptr, sparse_->csr_col_idx, sparse_->csr_bins, bins},
                   sp, {div_up(rows, 256), 1, 1});
    cmd.wait();
  }
}

SparsePage Matrix::raw_csr() const {
  require(!is_quantile, "Raw CSR is not available for QuantileDMatrix.");
  if (sparse_page) return *sparse_page;
  if (is_sparse()) {
    SparsePage page;
    page.offsets.resize(static_cast<std::size_t>(rows) + 1);
    auto const* rp = sparse_->csr_row_ptr.as<u32>();
    for (std::size_t r = 0; r <= rows; ++r) page.offsets[r] = rp[r];
    page.entries.resize(sparse_->nnz);
    auto const* ci = sparse_->csr_col_idx.as<u32>();
    auto const* cv = sparse_->csr_val.as<float>();
    for (u32 e = 0; e < sparse_->nnz; ++e) page.entries[e] = {ci[e], cv[e]};
    return page;
  }
  SparsePage page;
  page.offsets.reserve(static_cast<std::size_t>(rows) + 1);
  page.offsets.push_back(0);
  for (u32 r = 0; r < rows; ++r) {
    for (u32 c = 0; c < cols; ++c) {
      auto value = data.as<float>()[static_cast<std::size_t>(r) * cols + c];
      if (!std::isnan(value)) page.entries.push_back({c, value});
    }
    page.offsets.push_back(page.entries.size());
  }
  return page;
}
void Matrix::filter_missing(float missing) {
  if (std::isnan(missing)) return;
  if (is_sparse()) {
    Buffer row_counts(static_cast<std::size_t>(rows) * sizeof(u32));
    Buffer row_dirty(static_cast<std::size_t>(rows));
    Buffer flags(2 * sizeof(u32));
    flags.zero();
    Buffer new_ptr((static_cast<std::size_t>(rows) + 1) * sizeof(u32));
    SparseParams sp{rows, cols, sparse_->nnz, 0, missing, 0, 0, 1};
    auto row_groups = sparse_row_groups(sp);
    std::vector<Buffer> keepalive;
    {
      Command cmd("filter missing CSR");
      if (rows > 0)
        cmd.dispatch("sparse_count_csr",
                     {sparse_->csr_row_ptr, sparse_->csr_col_idx, sparse_->csr_val, row_counts, row_dirty, flags},
                     sp, {row_groups, 1, 1});
      prefix_sum_u32(cmd, row_counts, new_ptr, rows, keepalive);
      cmd.wait();
    }
    u32 new_nnz = new_ptr.as<u32>()[rows];
    if (new_nnz < sparse_->nnz) {
      Buffer new_col(static_cast<std::size_t>(new_nnz) * sizeof(u32));
      Buffer new_val(static_cast<std::size_t>(new_nnz) * sizeof(float));
      if (new_nnz > 0) {
        Command cmd("compact filtered CSR");
        cmd.dispatch("sparse_compact_csr",
                     {sparse_->csr_row_ptr, sparse_->csr_col_idx, sparse_->csr_val, new_ptr, new_col, new_val},
                     sp, {row_groups, 1, 1});
        cmd.wait();
      }
      auto updated = std::make_shared<SparseStorage>();
      updated->nnz = new_nnz;
      updated->csr_row_ptr = std::move(new_ptr);
      updated->csr_col_idx = std::move(new_col);
      updated->csr_val = std::move(new_val);
      sparse_ = std::move(updated);
      max_bin = 0;
      bins = {};
      materialized_dense_ = {};
    }
  } else {
    if (data.use_count() > 1) data = Buffer(data.data(), data.size());
    for (std::size_t i = 0; i < static_cast<std::size_t>(rows) * cols; ++i)
      if (data.as<float>()[i] == missing) data.as<float>()[i] = kNaN;
  }
  if (sparse_page) {
    auto filtered = std::make_shared<SparsePage>();
    filtered->offsets.push_back(0);
    for (u32 r = 0; r < rows; ++r) {
      for (auto i = sparse_page->offsets[r]; i < sparse_page->offsets[r + 1]; ++i) {
        auto entry = sparse_page->entries[i];
        if (entry.value != missing) filtered->entries.push_back(entry);
      }
      filtered->offsets.push_back(filtered->entries.size());
    }
    sparse_page = std::move(filtered);
  }
  ++generation;
  slice_parent_.reset(); slice_indices_ = {};
}
void Matrix::set_info(std::string const& field, Array const& a) {
  if (field == "group" || field == "qid") {
    group_ptr = {0};
    if (field == "group") {
      std::uint64_t sum = 0;
      for (std::size_t i = 0; i < a.size(); ++i) {
        auto v = a.at(i);
        require(v >= 0 && v <= rows && std::floor(v) == v, "Invalid group size.");
        sum += static_cast<std::uint64_t>(v);
        require(sum <= rows, "Invalid group structure.");
        group_ptr.push_back(sum);
      }
      require(sum == rows, "Group sizes must sum to the number of rows.");
    } else {
      require(a.size() == rows, "Query id length must equal the number of rows.");
      double last = -1;
      for (u32 r = 0; r < rows; ++r) {
        double v = a.at(r);
        require(v >= last && v >= 0 && std::floor(v) == v, "Query ids must be sorted nonnegative integers.");
        if (r && v != last) group_ptr.push_back(r);
        last = v;
      }
      group_ptr.push_back(rows);
    }
    ++generation;
    refresh_metadata(field);
    return;
  }
  set_info(field, a.floats(), {a.shape[0], a.shape.size() == 2 ? a.shape[1] : 1});
}
void Matrix::set_info(std::string const& field, std::vector<float> values,
                      std::array<std::size_t, 2> shape) {
  require(field == "label" || field == "weight" || field == "base_margin" || field == "label_lower_bound" || field == "label_upper_bound" || field == "feature_weights", "Unknown metadata field: " + field);
  if (field == "label" || field == "base_margin") {
    // Inplace prediction attaches margins to an empty proxy before feature
    // data arrives. As in MetaInfo::ReshapeInfo, defer row checks until then.
    if (shape[0] == SIZE_MAX) shape = {values.size(), 1};
    require(checked_product(shape[0], shape[1]) == values.size(), "Invalid metadata tensor shape.");
    if (rows && shape[0] != rows) {
      require(values.size() % rows == 0, "Metadata shape does not match the number of rows.");
      shape = {rows, values.size() / rows};
    }
    require(shape[1] <= UINT32_MAX, "Metadata columns exceed the index range.");
    if (field == "label") {
      bool finite = true;
      for (float value : values) finite &= std::isfinite(value);
      require(finite, "Label contains NaN, infinity or a value too large.");
      label_shape = shape;
      label_cols = std::max<std::size_t>(shape[1], 1);
    } else margin_shape = shape;
  }
  if (field == "weight" || field == "feature_weights") {
    bool valid = true;
    for (float value : values) valid &= std::isfinite(value) && value >= 0;
    require(valid, "Weights must be finite and nonnegative.");
    if (field == "feature_weights") require(values.empty() || values.size() == cols, "Feature weight length must match the number of columns.");
  }
  info[field] = std::move(values);
  ++generation;
  refresh_metadata(field);
}
std::vector<float> const& Matrix::get_info(std::string_view field) const {
  static std::vector<float> const empty;
  auto it = info.find(field);
  return it == info.end() ? empty : it->second;
}
namespace {
// Default row weights are immutable on both the host and GPU. Share up to
// 4 MiB across live matrices and retain older allocations through any
// existing prefixes. Setting explicit weights always allocates new storage.
Buffer unit_weights(u32 rows) {
  auto bytes = checked_product(rows, sizeof(float));
  if (rows > (1u << 20)) {
    auto buffer = Buffer::for_overwrite(bytes);
    std::fill_n(buffer.as<float>(), rows, 1.0f);
    return buffer;
  }
  static std::mutex mutex;
  static Buffer ones;
  std::lock_guard lock(mutex);
  if (!ones || ones.size() < bytes) {
    auto count = std::bit_ceil(std::max(1u, rows));
    ones = Buffer(count * sizeof(float));
    std::fill_n(ones.as<float>(), count, 1.0f);
  }
  return ones.prefix(bytes);
}
}  // namespace

void Matrix::refresh_metadata(std::string_view changed) {
  // The adapter sets metadata fields one by one. Keep unrelated buffers
  // alive and never mutate a buffer retained by an earlier GPU command.
  auto update = [&](std::string_view field, Buffer& dest, bool optional = false) {
    if (!changed.empty() && changed != field) return;
    auto const& values = get_info(field);
    if (values.empty()) {
      if (optional) dest = {};
      else {
        static Buffer const empty(0);
        dest = empty;
      }
      return;
    }
    dest = Buffer::for_overwrite(values.size() * sizeof(float));
    std::memcpy(dest.data(), values.data(), dest.size());
  };
  update("label", labels);
  update("base_margin", margins);
  update("label_lower_bound", lower_bounds, true);
  update("label_upper_bound", upper_bounds, true);
  if (!changed.empty() && changed != "weight" && changed != "group" && changed != "qid") return;
  auto const& w = get_info("weight");
  if (changed.empty() || changed == "weight") {
    if (w.empty()) {
      weights = unit_weights(rows);
    } else {
      update("weight", weights);
    }
  }
  sketch_weights = weights;
  // A proxy batch keeps the previous batch's group pointers until its own
  // query ids arrive. Expand group weights only for groups covering these rows.
  if (!w.empty() && !group_ptr.empty() && w.size() + 1 == group_ptr.size() && w.size() != rows &&
      group_ptr.back() == rows) {
    sketch_weights = Buffer::for_overwrite(static_cast<std::size_t>(rows) * sizeof(float));
    auto dest = sketch_weights.as<float>();
    for (std::size_t g = 0; g < w.size(); ++g)
      std::fill(dest + group_ptr[g], dest + group_ptr[g + 1], w[g]);
  }
}
void Matrix::quantize(u32 requested_bins, Matrix const* reference) {
  require(requested_bins >= 2 && requested_bins <= INT32_MAX, "max_bin must be in [2, 2147483647].");
  if (max_bin == requested_bins && (bins || (is_sparse() && sparse_->csr_bins))) return;
  require(!is_quantile, "Inconsistent max_bin between QuantileDMatrix and Booster.");
  if (reference) {
    require(reference->max_bin == requested_bins && reference->cols == cols, "Quantile reference does not match max_bin or feature count.");
    // The reference supplies effective types along with its cuts. Public type
    // names still belong to this input, as in IterativeDMatrix::InitFromCPU.
    categorical = reference->categorical;
  } else {
    auto const& weight = get_info("weight");
    require(weight.empty() || (group_ptr.empty() ? weight.size() == rows : weight.size() + 1 == group_ptr.size()),
            group_ptr.empty() ? "Number of weights must equal the number of rows." : "Ranking weights must have one entry per query group.");
    if (!categorical) update_feature_types();
  }
  auto types = categorical.as<std::uint8_t>();
  cuts_categorical_ = reference ? reference->cuts_categorical_ :
      std::any_of(types, types + cols, [](auto type) { return type != 0; });
  histogram_bins = std::max(1u, std::min(requested_bins, rows));
  MatrixParams p{rows, cols, static_cast<u32>(div_up(rows, 256) * 256), histogram_bins, requested_bins};
  Buffer slot_ranks;
  cut_counts = Buffer(cols * sizeof(u32)); cut_counts.zero();
  if (reference) {
    histogram_bins = reference->histogram_bins; p.bins = histogram_bins;
    cuts = reference->cuts; cut_counts = reference->cut_counts; cut_minima = reference->cut_minima;
    direct_cuts = reference->direct_cuts;
    cut_tile_size = reference->cut_tile_size; cut_tile_count = reference->cut_tile_count;
    summary_group_size = reference->summary_group_size; summary_batch_count = reference->summary_batch_count;
    weighted_summary_stages = reference->weighted_summary_stages;
    weighted_summary_batch_count = reference->weighted_summary_batch_count;
  } else {
    if (std::any_of(types, types + cols, [](auto type) { return type != 0; })) {
      Buffer invalid(sizeof(u32)); invalid.zero();
      Command statistics("categorical bin counts");
      if (is_sparse()) {
        if (sparse_->nnz > 0) {
          SparseParams sp{rows, cols, sparse_->nnz, 0, kNaN, 0, 0, 1};
          statistics.dispatch("category_statistics_csr",
                              {sparse_->csr_col_idx, sparse_->csr_val, categorical, cut_counts, invalid}, sp,
                              {div_up(sparse_->nnz, 256), 1, 1});
        }
      } else {
        statistics.dispatch("category_statistics", {data, categorical, cut_counts, invalid}, p,
                            {div_up(rows, 256), cols, 1});
      }
      quantize_seconds += statistics.wait(); ++quantize_commands;
      require(!invalid.as<u32>()[0], "Invalid categorical value: codes must be nonnegative and less than 16777216.");
      for (u32 c = 0; c < cols; ++c) if (types[c]) {
        cut_counts.as<u32>()[c] = std::max(1u, cut_counts.as<u32>()[c]);
        histogram_bins = std::max(histogram_bins, cut_counts.as<u32>()[c]);
      }
      p.bins = histogram_bins;
    }
    quantized_dense = false;
    slot_ranks = make_quantile_cuts(p);
  }
  auto bin_elem_bytes = histogram_bins <= 65534 ? sizeof(std::uint16_t) : sizeof(u32);
  Buffer prepacked_bins;
  u32 prepacked_chunk = 0;
  double precomputed_first_bin_share = -1.0;
  if (is_sparse()) {
    bins = {};
    auto slice_parent = slice_parent_.lock();
    bool pre_sliced_bins = reference && slice_parent.get() == reference &&
                           reference->generation == slice_parent_generation_ &&
                           static_cast<bool>(sparse_->csr_bins);
    if (!pre_sliced_bins) {
      sparse_->root_bins = {};
      sparse_->csr_bins = Buffer::for_overwrite(checked_product(sparse_->nnz, bin_elem_bytes));
      if (sparse_->nnz > 0) {
        SparseParams sp{rows, cols, sparse_->nnz, histogram_bins, kNaN, 0, 0, 1};
        Command command("quantize sparse CSR");
        command.dispatch("sparse_quantize_csr",
                         {sparse_->csr_col_idx, sparse_->csr_val, cuts, cut_counts, sparse_->csr_bins, categorical},
                         sp, {div_up(sparse_->nnz, 256), 1, 1});
        quantize_seconds += command.wait(); ++quantize_commands;
      }
    }
    quantized_dense = (static_cast<std::uint64_t>(sparse_->nnz) == static_cast<std::uint64_t>(rows) * cols) && rows > 0 && cols > 0;
  } else {
    if (!slot_ranks)
      bins = Buffer::for_overwrite(checked_product(checked_product(rows, cols), bin_elem_bytes));
    Buffer missing(sizeof(u32)); missing.zero();
    auto slice_parent = slice_parent_.lock();
    if (reference && slice_parent.get() == reference &&
        reference->generation == slice_parent_generation_ &&
        reference->bins && slice_indices_ && rows > 0 && cols > 0) {
      SliceParams sp{rows, reference->rows, cols, histogram_bins};
      Command command("slice quantized bins");
      command.dispatch(histogram_bins <= 65534 ? "slice_bins_u16" : "slice_bins_u32",
                       {reference->bins, slice_indices_, bins, missing}, sp, {div_up(rows, 256), cols, 1});
      quantize_seconds += command.wait(); ++quantize_commands;
      quantized_dense = !missing.as<u32>()[0];
    } else if (rows > 0 && cols > 0 && histogram_bins <= 256) {
      // Fuse quantize / resolve_cut_slots + pack_histogram_bins (+ missing plane) +
      // exact GPU first_bin_share() into a single coalesced pass!
      struct QuantizePackParams {
        u32 rows, cols, bins, chunk;
        u32 mask, do_pack, row_stride, col_stride;
      };
      static_assert(sizeof(QuantizePackParams) == 32);

      u32 default_chunk = std::max<u32>(1, std::min<u32>(4, static_cast<u32>(div_up(cols, 4))));
      auto word_groups = div_up(div_up(cols, 4), default_chunk) * default_chunk;
      auto num_chunks = word_groups / default_chunk;
      bool known_no_missing = (!reference && !slot_ranks && quantized_dense);
      bool alloc_mask = (histogram_bins == 256) && !known_no_missing;
      auto code_bytes = checked_product(checked_product(word_groups, rows), sizeof(u32));
      auto mask_bytes = alloc_mask
          ? div_up(checked_product(checked_product(num_chunks, rows), sizeof(std::uint16_t)), sizeof(u32)) * sizeof(u32)
          : 0;
      auto packed = Buffer::for_overwrite(code_bytes + mask_bytes);
      Buffer packed_mask = alloc_mask ? packed.subrange(code_bytes, mask_bytes) : packed;
      Buffer invalid(sizeof(u32)); invalid.zero();
      Buffer share_counts(checked_product(static_cast<std::size_t>(cols) * 2, sizeof(u32)));
      share_counts.zero();

      u32 row_stride = std::max<u32>(1, rows / 4096);
      u32 col_stride = std::max<u32>(1, cols / 1024);
      QuantizePackParams qp{rows, cols, histogram_bins, default_chunk,
                            static_cast<u32>(alloc_mask), 1u, row_stride, col_stride};
      Command command("quantize", true);
      if (slot_ranks) {
        command.dispatch("resolve_cut_slots_pack",
                         {bins, slot_ranks, packed, packed_mask, missing, invalid, share_counts},
                         qp, {div_up(rows, 256), num_chunks, 1});
      } else {
        command.dispatch("quantize_pack_dense",
                         {data, cuts, cut_counts, categorical, bins, packed, packed_mask,
                          missing, invalid, share_counts},
                         qp, {div_up(rows, 512), num_chunks, 1});
      }
      quantize_seconds += command.wait(); ++quantize_commands;
      quantized_dense = !missing.as<u32>()[0];
      if (!invalid.as<u32>()[0]) {
        prepacked_bins = (alloc_mask && quantized_dense) ? packed.prefix(code_bytes) : std::move(packed);
        prepacked_chunk = default_chunk;
      }
      auto const* sc = share_counts.as<u32>();
      double total = 0;
      u32 sampled = 0;
      for (u32 f = 0; f < cols; f += col_stride, ++sampled) {
        u32 present = sc[static_cast<std::size_t>(f) * 2];
        u32 first = sc[static_cast<std::size_t>(f) * 2 + 1];
        if (present) total += double(first) / double(present);
      }
      precomputed_first_bin_share = sampled ? (total / sampled) : 0.0;
    } else {
      Command command("quantize");
      if (slot_ranks)
        command.dispatch("resolve_cut_slots", {bins, slot_ranks, missing}, p, {div_up(rows, 256), cols, 1});
      else
        command.dispatch("quantize", {data, cuts, cut_counts, bins, categorical, missing}, p, {div_up(rows, 256), cols, 1});
      quantize_seconds += command.wait(); ++quantize_commands;
      quantized_dense = !missing.as<u32>()[0];
    }
  }
  max_bin = requested_bins;
  quantized_types_changed_ = reference && reference->quantized_types_changed_;
  partition_data_ = {}; partition_bounds_ = {};
  packed_bins_ = std::move(prepacked_bins);
  packed_chunk_ = prepacked_chunk;
  nonzero_csc_ = {}; nonzero_csc_built_ = false;
  first_bin_share_ = precomputed_first_bin_share;
  export_cuts();
}
void Matrix::decode_quantiles(Buffer const& output, bool representative, bool numeric_only) const {
  if (is_sparse()) {
    QuantileValueParams p{sparse_->nnz, cols, histogram_bins, static_cast<u32>(representative), static_cast<u32>(numeric_only)};
    if (sparse_->nnz > 0) {
      Command command("reconstruct sparse quantile values");
      command.dispatch("sparse_decode_quantiles_csr",
                       {sparse_->csr_col_idx, sparse_->csr_bins, cuts, categorical, output}, p,
                       {div_up(sparse_->nnz, 256), 1, 1});
      command.wait();
    }
    return;
  }
  QuantileValueParams p{rows, cols, histogram_bins, static_cast<u32>(representative), static_cast<u32>(numeric_only)};
  Command command("reconstruct quantile values");
  command.dispatch("quantile_values", {bins, cuts, categorical, output}, p,
                   {div_up(rows, 32), div_up(cols, 32), 1}, {32, 8, 1});
  command.wait();
}
void Matrix::finish_quantile() {
  require(max_bin && (bins || (is_sparse() && sparse_->csr_bins)), "QuantileDMatrix must be quantized before reconstruction.");
  is_quantile = true;
  sparse_page.reset();
  if (is_sparse()) {
    decode_quantiles(sparse_->csr_val, false);
    std::lock_guard lock(recode_mutex_);
    sparse_->csc_col_ptr = {}; sparse_->csc_row_idx = {}; sparse_->csc_val = {};
    materialized_dense_ = {};
    recoded_data_ = {}; recoded_categories_ = nullptr;
    return;
  }
  if (data.use_count() > 1) data = Buffer::for_overwrite(data.size());
  decode_quantiles(data, false);
  std::lock_guard lock(recode_mutex_);
  recoded_data_ = {}; recoded_categories_ = nullptr;
}
void Matrix::update_feature_types() {
  if (!cols) return;
  std::vector<std::uint8_t> types(cols, 0);
  for (u32 c = 0; c < feature_types.size(); ++c) types[c] = feature_types[c] == "c";
  if (categorical.size() == types.size() && categorical &&
      std::equal(types.begin(), types.end(), categorical.as<std::uint8_t>())) return;
  categorical = Buffer(types.data(), types.size());
  quantized_types_changed_ = quantized_types_changed_ || max_bin != 0;
  if (max_bin) export_cuts();
  if (is_quantile) {
    if (is_sparse()) {
      Buffer next(sparse_->csr_val.size());
      decode_quantiles(next, false);
      sparse_->csr_val = std::move(next);
      sparse_->csc_col_ptr = {}; sparse_->csc_row_idx = {}; sparse_->csc_val = {};
    } else {
      Buffer next(data.size());
      decode_quantiles(next, false);
      data = std::move(next);
    }
  }
  ++generation;
  slice_parent_.reset(); slice_indices_ = {};
  std::lock_guard lock(recode_mutex_);
  materialized_dense_ = {};
  recoded_data_ = {}; recoded_categories_ = nullptr;
  partition_data_ = {}; partition_bounds_ = {};
}
Buffer Matrix::export_data() const {
  if (!is_quantile) return dense_data();
  if (is_sparse()) {
    auto total = static_cast<std::uint64_t>(checked_product(rows, cols));
    Buffer output(checked_product(total, sizeof(float)));
    if (total > 0) {
      Buffer rep_val(checked_product(sparse_->nnz, sizeof(float)));
      decode_quantiles(rep_val, true);
      SparseParams sp{rows, cols, sparse_->nnz, 0, kNaN, 0, 0, 1};
      Command cmd("export sparse quantile matrix");
      cmd.dispatch("sparse_fill_nan", {output}, total, {div_up(total, 256), 1, 1});
      if (rows > 0 && sparse_->nnz > 0)
        cmd.dispatch("sparse_scatter_dense",
                     {sparse_->csr_row_ptr, sparse_->csr_col_idx, rep_val, output},
                     sp, {div_up(rows, 256), 1, 1});
      cmd.wait();
    }
    return output;
  }
  auto output = Buffer::for_overwrite(data.size());
  decode_quantiles(output, true);
  return output;
}
Buffer Matrix::partition_data() const {
  if (is_sparse()) {
    if (!quantized_types_changed_ || (is_quantile && cuts_categorical_)) return sparse_->csr_val;
    std::lock_guard lock(recode_mutex_);
    if (!partition_data_) {
      partition_data_ = Buffer(checked_product(sparse_->nnz, sizeof(float)));
      decode_quantiles(partition_data_, false, !cuts_categorical_);
    }
    return partition_data_;
  }
  if (!quantized_types_changed_ || (is_quantile && cuts_categorical_)) return data;
  std::lock_guard lock(recode_mutex_);
  if (!partition_data_) {
    partition_data_ = Buffer(data.size());
    decode_quantiles(partition_data_, false, !cuts_categorical_);
  }
  return partition_data_;
}
Buffer Matrix::packed_bins(u32 chunk) const {
  if (!bins || !rows || !cols || histogram_bins > 256) return {};
  std::lock_guard lock(recode_mutex_);
  if (packed_chunk_ != chunk) {
    // Built once per quantization and chunk width. An unrepresentable code
    // is also remembered, so later trees do not repeat the conversion.
    auto groups = div_up(div_up(cols, 4), chunk) * chunk;
    bool mask = packed_bins_masked();
    auto code_bytes = checked_product(checked_product(groups, rows), sizeof(u32));
    auto mask_bytes = mask ? div_up(checked_product(checked_product(groups / chunk, rows), sizeof(std::uint16_t)),
                                    sizeof(u32)) * sizeof(u32) : 0;
    auto packed = Buffer::for_overwrite(code_bytes + mask_bytes);
    Buffer invalid(sizeof(u32)); invalid.zero();
    PackBinsParams p{rows, cols, histogram_bins, chunk, mask};
    Command command("pack histogram bins");
    command.dispatch("pack_histogram_bins", {bins, packed, invalid}, p, {div_up(rows, 256), groups, 1});
    if (mask)
      command.dispatch("pack_histogram_missing", {bins, packed}, p, {div_up(rows, 256), groups / chunk, 1});
    command.wait();
    packed_bins_ = invalid.as<u32>()[0] ? Buffer{} : std::move(packed);
    packed_chunk_ = chunk;
  }
  return packed_bins_;
}
Matrix::NonzeroCsc Matrix::nonzero_csc() const {
  if (!bins || !rows || !cols || !quantized_dense || histogram_bins > 256 || rows > (1u << 24)) return {};
  std::lock_guard lock(recode_mutex_);
  if (!nonzero_csc_built_) {
    Buffer col_counts(checked_product(cols, sizeof(u32)));
    PackBinsParams p{rows, cols, histogram_bins, 0, 0};
    {
      Command command("count nonzero histogram bins");
      command.dispatch("count_nonzero_bins", {bins, col_counts}, p, {cols, 1, 1});
      command.wait();
    }
    Buffer col_ptr(checked_product(std::size_t(cols) + 1, sizeof(u32)));
    auto const* counts = col_counts.as<u32>();
    auto* ptr = col_ptr.as<u32>();
    std::uint64_t total = 0;
    for (u32 f = 0; f < cols; ++f) {
      ptr[f] = static_cast<u32>(total);
      total += counts[f];
    }
    ptr[cols] = static_cast<u32>(total);
    if (total <= UINT32_MAX) {
      Buffer entries(checked_product(std::max<std::size_t>(total, 1), sizeof(u32)));
      if (total > 0) {
        Command command("fill nonzero histogram bins");
        command.dispatch("fill_nonzero_bins", {bins, col_ptr, entries}, p, {cols, 1, 1});
        command.wait();
      }
      nonzero_csc_ = NonzeroCsc{std::move(col_ptr), std::move(entries), static_cast<u32>(total)};
    }
    nonzero_csc_built_ = true;
  }
  return nonzero_csc_;
}
double Matrix::first_bin_share() const {
  if (!bins || !rows || !cols || histogram_bins > 65534) return 0;
  std::lock_guard lock(recode_mutex_);
  if (first_bin_share_ < 0) {
    // Canonical bins are column-major uint16 codes; 65535 marks a missing value.
    // At most 1024 evenly spaced features keep the one-time scan short.
    auto codes = bins.as<std::uint16_t>();
    std::uint32_t stride = std::max<std::uint32_t>(1, rows / 4096);
    u32 feature_stride = std::max<u32>(1, cols / 1024), sampled = 0;
    double total = 0;
    for (u32 feature = 0; feature < cols; feature += feature_stride, ++sampled) {
      std::uint64_t present = 0, first = 0;
      auto column = codes + std::size_t(feature) * rows;
      for (u32 row = 0; row < rows; row += stride) {
        auto code = column[row];
        if (code == 65535) continue;
        ++present;
        first += code == 0;
      }
      if (present) total += double(first) / double(present);
    }
    first_bin_share_ = total / sampled;
  }
  return first_bin_share_;
}
Buffer Matrix::partition_category_bounds() const {
  if (!quantized_types_changed_ || cuts_categorical_) return {};
  std::lock_guard lock(recode_mutex_);
  if (!partition_bounds_) {
    partition_bounds_ = Buffer(cols * sizeof(float));
    MatrixParams p{rows, cols, 0, histogram_bins, max_bin};
    Command command("quantile partition boundaries");
    command.dispatch("quantile_category_bounds", {cuts, cut_counts, partition_bounds_}, p,
                     {div_up(cols, 256), 1, 1});
    command.wait();
  }
  return partition_bounds_;
}
void Matrix::export_cuts() {
  cut_ptr = {0}; cut_values.clear();
  cuts_sorted = true;
  for (u32 c = 0; c < cols; ++c) {
    auto n = cut_counts.as<u32>()[c];
    auto values = cuts.as<float>() + static_cast<std::size_t>(c) * histogram_bins;
    if (!categorical.as<std::uint8_t>()[c]) cut_values.push_back(-std::numeric_limits<float>::infinity());
    cut_values.insert(cut_values.end(), values, values + n);
    cut_ptr.push_back(cut_values.size());
    if (cuts_sorted && n > 1) {
      for (u32 j = 0; j + 1 < n; ++j) {
        if (!(values[j] <= values[j + 1])) { cuts_sorted = false; break; }
      }
    }
  }
}
std::shared_ptr<Matrix> Matrix::slice(std::span<int const> indices, bool allow_groups) const {
  require(group_ptr.empty() || allow_groups, "Slicing does not support group structure unless allow_groups=True.");
  require(is_simple && !is_quantile, "Slicing DMatrix is not supported for external memory.");
  require(indices.size() <= UINT32_MAX, "DMatrix slice exceeds the row index range.");
  auto result = std::make_shared<Matrix>();
  result->rows = indices.size(); result->cols = cols;
  std::optional<Command> gather;
  if (!indices.empty() && cols) {
    // Keep the validated indices for bin slicing even after the caller
    // releases or changes its index array.
    auto& index = result->slice_indices_;
    index = Buffer::for_overwrite(indices.size_bytes());
    std::memcpy(index.data(), indices.data(), indices.size_bytes());
    indices = {index.as<int>(), indices.size()};
    result->slice_parent_ = shared_from_this();
    result->slice_parent_generation_ = generation;
  }
  auto check = [&](int idx) {
    require(idx >= 0 && static_cast<u32>(idx) < rows, "DMatrix slice index out of bounds.");
  };
  if (is_sparse()) {
    auto sliced = std::make_shared<SparseStorage>();
    sliced->csr_row_ptr = Buffer::for_overwrite((indices.size() + 1) * sizeof(u32));
    auto source = sparse_->csr_row_ptr.as<u32>();
    auto dest = sliced->csr_row_ptr.as<u32>();
    // Compute offsets during validation. Repeating a row can exceed
    // the CSR index range even if both the parent and row count fit.
    std::uint64_t total = 0;
    dest[0] = 0;
    for (std::size_t i = 0; i < indices.size(); ++i) {
      auto idx = indices[i];
      check(idx);
      total += source[static_cast<u32>(idx) + 1] - source[idx];
      require(total <= 0x7fffffffu, "DMatrix slice exceeds the sparse entry index range.");
      dest[i + 1] = static_cast<u32>(total);
    }
    sliced->nnz = static_cast<u32>(total);
    sliced->csr_col_idx = Buffer::for_overwrite(total * sizeof(u32));
    sliced->csr_val = Buffer::for_overwrite(total * sizeof(float));
    bool copy_bins = max_bin != 0 && static_cast<bool>(sparse_->csr_bins);
    if (copy_bins) {
      auto bin_bytes = histogram_bins <= 65534 ? sizeof(std::uint16_t) : sizeof(u32);
      sliced->csr_bins = Buffer::for_overwrite(total * bin_bytes);
    }
    if (total) {
      SparseParams sp{result->rows, cols, sliced->nnz, histogram_bins, kNaN, copy_bins ? 1u : 0u, 0, 1};
      Buffer dummy(0);
      gather.emplace("slice sparse CSR scatter");
      gather->dispatch("sparse_slice_scatter",
                       {sparse_->csr_row_ptr, sparse_->csr_col_idx, sparse_->csr_val,
                        copy_bins ? sparse_->csr_bins : dummy, result->slice_indices_, sliced->csr_row_ptr,
                        sliced->csr_col_idx, sliced->csr_val, copy_bins ? sliced->csr_bins : dummy},
                       sp, {div_up(result->rows, 256), 1, 1});
      gather->commit();
    }
    // Matrix() provides a placeholder for empty dense matrices. A sparse
    // slice has no dense values, including when used as a validation set.
    result->data = {};
    result->sparse_ = std::move(sliced);
  } else {
    for (auto idx : indices) check(idx);
    result->data = Buffer::for_overwrite(checked_product(checked_product(indices.size(), cols), sizeof(float)));
    if (!indices.empty() && cols) {
      SliceParams sp{result->rows, rows, cols, 0};
      gather.emplace("slice rows");
      gather->dispatch("slice_rows_dense", {data, result->slice_indices_, result->data}, sp,
                       {div_up(cols, 16), div_up(result->rows, 16), 1}, {16, 16, 1});
      gather->commit();
    }
  }
  // Gather host metadata while the GPU copies matrix values.
  auto slice_info = [&](std::vector<float> const& values, std::size_t columns) {
    std::vector<float> out(checked_product(indices.size(), columns));
    if (columns == 1) {
      for (std::size_t i = 0; i < indices.size(); ++i) out[i] = values[indices[i]];
    } else if (columns) {
      for (std::size_t i = 0; i < indices.size(); ++i)
        std::copy_n(values.data() + indices[i] * columns, columns, out.data() + i * columns);
    }
    return out;
  };
  if (sparse_page) {
    result->sparse_page = std::make_shared<SparsePage>();
    auto& page = *result->sparse_page;
    page.offsets.reserve(indices.size() + 1);
    page.offsets.push_back(0);
    for (auto row : indices) {
      auto begin = sparse_page->entries.begin() + sparse_page->offsets[row];
      auto end = sparse_page->entries.begin() + sparse_page->offsets[row + 1];
      page.entries.insert(page.entries.end(), begin, end);
      page.offsets.push_back(page.entries.size());
    }
  }
  for (auto const& [field, metadata] : info) {
    if (field == "label" || field == "base_margin") continue;
    if (field == "feature_weights") { result->info[field] = metadata; continue; }
    // Like the reference, grouped slicing drops group weights and pointers.
    // Python's CV adapter reconstructs the group boundaries after slicing.
    if (field == "weight" && !group_ptr.empty() && metadata.size() + 1 == group_ptr.size()) continue;
    require(metadata.empty() || (rows && metadata.size() % rows == 0), "Cannot slice group weights as row weights.");
    auto columns = rows ? metadata.size() / rows : 0;
    result->info[field] = slice_info(metadata, columns);
  }
  for (auto field : {"label", "base_margin"}) {
    auto const& metadata = get_info(field);
    auto shape = std::string_view(field) == "label" ? label_shape : margin_shape;
    auto columns = metadata.size() == rows ? 1 : shape[1];
    require(metadata.empty() || (rows && shape[0] == rows), "Cannot slice metadata with an inconsistent row count.");
    result->info[field] = slice_info(metadata, columns);
    auto& output_shape = std::string_view(field) == "label" ? result->label_shape : result->margin_shape;
    output_shape = {indices.size(), columns};
  }
  result->feature_names = feature_names; result->feature_types = feature_types;
  result->label_cols = std::max<std::size_t>(result->label_shape[1], 1); result->categories = categories;
  result->category_sorted_idx = category_sorted_idx;
  result->refresh_metadata();
  if (gather) gather->wait();
  return result;
}
void Matrix::append(Matrix const& batch) {
  require(rows == 0 || cols == batch.cols, "Iterator batches have different feature counts.");
  require(std::uint64_t(rows) + batch.rows <= UINT32_MAX, "Iterator exceeds row index range.");
  require(batch.group_ptr.empty() || batch.group_ptr.back() == batch.rows,
          "Query group sizes must sum to the number of rows in each iterator batch.");
  auto new_rows = rows + batch.rows;
  auto stack_shape = [&](auto left, auto const& right, std::string_view field) {
    require(!left[1] || left[1] == right[1], "Iterator batches have inconsistent metadata columns.");
    if (!left[1]) left[1] = right[1];
    require(left[0] <= SIZE_MAX - right[0], "Iterator metadata exceeds the shape range.");
    left[0] += right[0];
    require(checked_product(left[0], left[1]) == get_info(field).size() + batch.get_info(field).size(),
            "Inconsistent metadata size after concatenation.");
    return left;
  };
  auto new_label_shape = stack_shape(label_shape, batch.label_shape, "label");
  auto new_margin_shape = stack_shape(margin_shape, batch.margin_shape, "base_margin");
  bool can_append_sparse = batch.is_sparse() && (rows == 0 || (is_sparse() && categories == batch.categories)) &&
                           ((rows == 0 ? 0ull : std::uint64_t(sparse_->nnz)) + batch.sparse_->nnz <= 0x7fffffffu);
  if (sparse_page || batch.sparse_page || (!can_append_sparse && (is_sparse() || batch.is_sparse()))) {
    if (!sparse_page)
      sparse_page = std::make_shared<SparsePage>(rows ? raw_csr() : SparsePage{{0}, {}});
    auto incoming = batch.raw_csr();
    auto offset = sparse_page->entries.size();
    sparse_page->entries.insert(sparse_page->entries.end(), incoming.entries.begin(), incoming.entries.end());
    for (std::size_t r = 1; r < incoming.offsets.size(); ++r)
      sparse_page->offsets.push_back(offset + incoming.offsets[r]);
  }
  if (can_append_sparse) {
    if (!rows) sparse_ = std::make_shared<SparseStorage>();
    u32 old_nnz = sparse_->nnz, add_nnz = batch.sparse_->nnz;
    auto total = static_cast<std::size_t>(old_nnz) + add_nnz;
    sparse_->csr_row_ptr.reserve((static_cast<std::size_t>(new_rows) + 1) * sizeof(u32),
                                 rows ? (static_cast<std::size_t>(rows) + 1) * sizeof(u32) : 0);
    sparse_->csr_col_idx.reserve(total * sizeof(u32), old_nnz * sizeof(u32));
    sparse_->csr_val.reserve(total * sizeof(float), old_nnz * sizeof(float));
    auto* dst_rp = sparse_->csr_row_ptr.as<u32>();
    if (!rows) dst_rp[0] = 0;
    auto const* add_rp = batch.sparse_->csr_row_ptr.as<u32>();
    for (std::size_t r = 1; r <= batch.rows; ++r) dst_rp[rows + r] = old_nnz + add_rp[r];
    if (add_nnz) {
      std::copy_n(batch.sparse_->csr_col_idx.as<u32>(), add_nnz, sparse_->csr_col_idx.as<u32>() + old_nnz);
      std::copy_n(batch.sparse_->csr_val.as<float>(), add_nnz, sparse_->csr_val.as<float>() + old_nnz);
    }
    sparse_->root_bins = {};
    sparse_->csr_lookup = {};
    sparse_->nnz = static_cast<u32>(total);
    data = {};
  } else {
    auto batch_data = rows ? batch.data_for_categories(categories) : batch.dense_data();
    if (rows && batch.is_sparse()) {
      batch_data = batch_data.native() == batch.sparse_->csr_val.native() ? batch.dense_data() :
                   scatter_dense(*batch.sparse_, batch_data, batch.rows, batch.cols);
    }
    if (!rows) {
      // A one-batch iterator can share the proxy's owned, normalized
      // storage. Growing or reconstructing the matrix detaches it.
      data = batch_data;
    } else if (batch.rows || is_sparse()) {
      auto bytes = checked_product(checked_product(new_rows, batch.cols), sizeof(float));
      auto previous = static_cast<std::size_t>(rows) * cols;
      if (is_sparse()) data = dense_data();
      data.reserve(bytes, previous * sizeof(float));
      std::copy_n(batch_data.as<float>(), static_cast<std::size_t>(batch.rows) * batch.cols, data.as<float>() + previous);
    }
    sparse_.reset();
  }
  for (auto const& [field, metadata] : batch.info) {
    if (field == "feature_weights") info[field] = metadata;
    else info[field].insert(info[field].end(), metadata.begin(), metadata.end());
  }
  if (!batch.group_ptr.empty()) {
    if (group_ptr.empty()) group_ptr = {0};
    for (std::size_t i = 1; i < batch.group_ptr.size(); ++i) group_ptr.push_back(rows + batch.group_ptr[i]);
  }
  if (!rows) { categories = batch.categories; category_sorted_idx = batch.category_sorted_idx; }
  rows = new_rows; cols = batch.cols;
  label_shape = new_label_shape; margin_shape = new_margin_shape;
  label_cols = std::max<std::size_t>(label_shape[1], 1);
  materialized_dense_ = {};
  feature_names = batch.feature_names; feature_types = batch.feature_types;
  max_bin = 0; bins = {}; ++generation;
  slice_parent_.reset(); slice_indices_ = {};
  packed_bins_ = {}; packed_chunk_ = 0; nonzero_csc_ = {}; nonzero_csc_built_ = false; first_bin_share_ = -1;
}
void Matrix::finish_batches() {
  // Keep capacity while appending. Present only the initialized prefix
  // to consumers and upload the assembled metadata once.
  if (is_sparse()) {
    sparse_->csr_row_ptr = sparse_->csr_row_ptr.prefix((static_cast<std::size_t>(rows) + 1) * sizeof(u32));
    sparse_->csr_col_idx = sparse_->csr_col_idx.prefix(sparse_->nnz * sizeof(u32));
    sparse_->csr_val = sparse_->csr_val.prefix(sparse_->nnz * sizeof(float));
  } else {
    data = data.prefix(checked_product(checked_product(rows, cols), sizeof(float)));
  }
  refresh_metadata();
}
}  // namespace metalgb
