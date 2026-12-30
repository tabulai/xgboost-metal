"""Supplementary fit-only benchmark. Run from the repository root with three build directories and an input directory."""
import ctypes, hashlib, itertools, json, os, random, statistics, subprocess, sys, time
from pathlib import Path
sys.path.insert(0, str(Path("benchmarks").resolve()))
import paired_metal as suite
ROOT = Path(__file__).resolve().parent
FOCUS = ("dart", "vector", "linear")
ARMS = ("v015", "v016", "local")

def worker(root, images):
    sys.path.insert(0, str(root / 'python-package'))
    import scipy
    import xgboost as xgb
    assert Path(xgb.core._LIB._name).resolve() == root / 'lib/libxgboost.dylib'
    assert Path(xgb.__file__).resolve().parent == root / 'python-package/xgboost'
    assert xgb.build_info()['USE_METAL'] and not xgb.build_info()['DEBUG']
    archive = json.loads(Path("benchmarks/results/2026-12-30/paired-100.json").read_text())["results"]["cases"]
    def fit(rounds):
        if case in suite.IMAGES:
            t0 = time.perf_counter_ns()
            model = xgb.XGBClassifier(**params, n_estimators=rounds).fit(X, y)
            ms = (time.perf_counter_ns() - t0) / 1.e6
            prediction = model.predict_proba(query)
            booster = model.get_booster()
        else:
            matrix = xgb.QuantileDMatrix if case == "quantile-dmatrix" else xgb.DMatrix
            train = matrix(X, label=y, nthread=1, **meta)
            evals = []
            if case == "eval":
                evals.append((train, "train"))
            if case == "eval-valid":
                evals.append((xgb.DMatrix(query, label=test, nthread=1), "valid"))
            t0 = time.perf_counter_ns()
            booster = xgb.train(params, train, rounds, evals=evals, evals_result={}, verbose_eval=False)
            ms = (time.perf_counter_ns() - t0) / 1.e6
            features = {k:v for k,v in meta.items() if k in ("feature_types","enable_categorical")}
            prediction = booster.predict(xgb.DMatrix(query, nthread=1, **features))
        if rounds == 20:
            return {}
        value = ctypes.c_char_p()
        xgb.core._check_call(xgb.core._LIB.XGBoosterMetalProfile(booster.handle, ctypes.byref(value)))
        profile = json.loads(value.value)
        assert suite.array_record(prediction) == archive[case]['prediction'], case
        for fmt in ("json", "ubj"):
            assert hashlib.sha256(booster.save_raw(raw_format=fmt)).hexdigest()==archive[case]['model_'+fmt+'_sha256'], (case,fmt)
        return dict(ms=ms, gpu_ms=1000*sum(profile["gpu_seconds"].values()), commands=profile["command_buffers"])
    for request in sys.stdin:
        task = request.strip()
        if task != 'fit':
            case = task
            X,y,query,test,params,meta = suite.workload(case, images)
        print(json.dumps(fit(100 if task=='fit' else 20)), flush=True)

def main():
    builds = {k: Path(v).resolve() for k,v in zip(ARMS,sys.argv[1:4])}
    folder = ROOT / sys.argv[5]
    folder.mkdir()
    env = {k:v for k,v in os.environ.items() if k not in suite.REMOVE and not k.startswith(("MTL_","METALGB_","XGB_METAL_","DYLD_"))}
    procs = {}
    def request(arm, task):
        proc = procs[arm]
        proc.stdin.write(task+'\n')
        proc.stdin.flush()
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError((arm, task, proc.poll()))
        return json.loads(line)
    try:
        pins = {k:suite.fingerprint(root) for k,root in builds.items()}
        names = list(sys.argv[6:]) or list(FOCUS)+[n for n in suite.STANDARD + suite.IMAGES if n not in FOCUS]
        suite.save(folder/'manifest.json',dict(builds=pins,start=suite.now(),cases=names,script=suite.sha(Path(__file__))))
        for arm, root in builds.items():
            procs[arm] = subprocess.Popen([sys.executable, '-B', __file__, '--worker', str(root), sys.argv[4]],
                                          env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
        rng=random.Random(271)
        for case in names:
            for arm in ARMS:
                request(arm,case)
            trials=[]
            for _ in range(5 if case in FOCUS else 1):
                orders = list(itertools.permutations(ARMS))
                rng.shuffle(orders)
                for order in orders:
                    trials.append(dict(order=order, load=os.getloadavg()[0], results={arm:request(arm,'fit') for arm in order}))
            suite.save(folder/(case+'.json'),trials)
            times = [statistics.median(t['results'][a]['ms'] for t in trials) for a in ARMS]
            print(f"{case:18s} {times[0]:7.2f} {times[1]:7.2f} {times[2]:7.2f}   vs .5 {times[0]/times[2]:.3f}x   vs .6 {times[1]/times[2]:.3f}x",flush=True)
        assert {k:suite.fingerprint(root) for k,root in builds.items()}==pins
        print('Verified hashes of every model and prediction, and all source and library fingerprints.',flush=True)
    finally:
        for p in procs.values():
            p.stdin.close()
            p.wait()

if sys.argv[1]=='--worker':
    worker(Path(sys.argv[2]),sys.argv[3])
else:
    main()
