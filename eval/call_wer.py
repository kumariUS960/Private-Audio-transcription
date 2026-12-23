"""WER and cpWER of transcribed calls against the fixture scripts (syn_NNN.wav calls only).

Usage, from the repo root: python eval/call_wer.py [folder of raw transcripts, default data/restricted/raw]
"""
import glob, json, pathlib, subprocess, sys, tempfile
raw_dir = sys.argv[1] if len(sys.argv) > 1 else "data/restricted/raw"
tmp = pathlib.Path(tempfile.mkdtemp())
for f in sorted(glob.glob(f"{raw_dir}/*.json")):
    hyp = json.load(open(f))
    ref_file = pathlib.Path("fixtures/transcripts") / (pathlib.Path(hyp["source"]["file_name"]).stem + ".json")
    if not ref_file.exists():
        continue
    (tmp / "ref.json").write_text(json.dumps(json.load(open(ref_file))["segments"]))
    (tmp / "hyp.json").write_text(json.dumps(hyp["segments"]))
    out = subprocess.run([sys.executable, "eval/evaluate.py", "--ref", str(tmp / "ref.json"),
                          "--hyp", str(tmp / "hyp.json"), "--json"], capture_output=True, text=True)
    if out.returncode:
        print(ref_file.stem, "failed:", out.stderr.strip()[-150:]); continue
    r = json.loads(out.stdout)
    print(ref_file.stem, "WER", r["wer"]["wer"], "cpWER", r["cpwer"]["cpwer"])
