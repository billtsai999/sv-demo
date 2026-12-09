"""
Pre-publish check: run it in the repository root before every `git push`, and once more before making
the repository public. Reports anything that should not be published:

  - files git would commit that look like data (audio, csv, logs, datasets, model weights) or are large
  - real names, personal paths (/Users/<you>), e-mail addresses, things that look like keys or tokens
  - Chinese text (left-over comments / UI strings), if --cjk is given
  - Nordic license headers (fine, but those files must keep their header and are not MIT)
  - the same checks over the WHOLE git history (--history): a file deleted later is still published

    python tools/repo_check.py --names "name1,name2,name3" --user <mac-user-name>
    python tools/repo_check.py --names "..." --user <mac-user-name> --history

Exit code 1 if something must be fixed (warnings alone give 0).
"""
import argparse
import os
import re
import subprocess
import sys

DATA_EXT = {".wav", ".flac", ".mp3", ".m4a", ".csv", ".log", ".npz", ".npy", ".h5", ".keras", ".tflite",
            ".tar", ".gz", ".zip", ".bak", ".pkl", ".pt", ".onnx"}
TEXT_EXT = {".py", ".c", ".h", ".md", ".txt", ".conf", ".yaml", ".yml", ".json", ".sh", ".cmake", ".overlay",
            ".dts", ".dtsi", ".toml", ".cfg", ".ini", ".rst", ""}
MAX_BYTES = 1_000_000
SECRET = re.compile(r"(api[_-]?key|secret|token|passw(or)?d)\s*[:=]\s*['\"][^'\"]{8,}|"
                    r"\b(ghp_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9_-]{20,}|AKIA[0-9A-Z]{16}|hf_[A-Za-z0-9]{20,})", re.I)
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
EMAIL_OK = ("noreply@", "example.com", "users.noreply.github.com")
NORDIC = re.compile(r"LicenseRef-Nordic|Nordic Semiconductor ASA")
CJK = re.compile(r"[\u3000-\u303f\u3400-\u9fff\uff00-\uffef]")


def git(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True, check=False).stdout


def tracked_files():
    """files that are committed or would be committed by `git add -A` (untracked, not ignored)"""
    out = git("ls-files", "--cached", "--others", "--exclude-standard")
    return [f for f in out.splitlines() if f and os.path.isfile(f)]


def check_text(path, text, a, issues, warns):
    for n in a.names:
        for m in re.finditer(r"(?<![A-Za-z])%s(?![A-Za-z])" % re.escape(n), text, re.I):
            line = text.count("\n", 0, m.start()) + 1
            issues.append("%s:%d  real name '%s'" % (path, line, m.group(0)))
    if a.user:
        for m in re.finditer(r"/Users/%s|/home/%s" % (re.escape(a.user), re.escape(a.user)), text):
            issues.append("%s:%d  personal path" % (path, text.count("\n", 0, m.start()) + 1))
    for m in SECRET.finditer(text):
        issues.append("%s:%d  looks like a key / password" % (path, text.count("\n", 0, m.start()) + 1))
    for m in EMAIL.finditer(text):
        if not any(ok in m.group(0) for ok in EMAIL_OK):
            warns.append("%s:%d  e-mail address %s" % (path, text.count("\n", 0, m.start()) + 1, m.group(0)))
    if a.cjk:
        lines = [k + 1 for k, l in enumerate(text.splitlines()) if CJK.search(l)]
        if lines:
            warns.append("%s  Chinese text on lines %s%s" % (path, ",".join(map(str, lines[:10])),
                                                               " ..." if len(lines) > 10 else ""))


def check_files(a):
    issues, warns, nordic = [], [], []
    files = tracked_files()
    for f in files:
        ext = os.path.splitext(f)[1].lower()
        size = os.path.getsize(f)
        if ext in DATA_EXT:
            issues.append("%s  data file (%s) - remove it / add it to .gitignore" % (f, ext))
            continue
        if size > MAX_BYTES:
            issues.append("%s  large file (%.1f MB)" % (f, size / 1e6))
            continue
        if ext not in TEXT_EXT and not f.endswith((".gitignore", "LICENSE", "Kconfig")) and \
                not os.path.basename(f).startswith("Kconfig"):
            warns.append("%s  unknown file type - check it by hand" % f)
            continue
        try:
            text = open(f, encoding="utf-8").read()
        except UnicodeDecodeError:
            warns.append("%s  not UTF-8 text - check it by hand" % f)
            continue
        if f == "tools/repo_check.py":
            continue
        check_text(f, text, a, issues, warns)
        if NORDIC.search(text[:600]):
            nordic.append(f)
    return files, issues, warns, nordic


def check_history(a):
    issues, warns = [], []
    revs = git("rev-list", "--all").split()
    seen = set()
    for r in revs:
        for line in git("ls-tree", "-r", "-l", r).splitlines():
            meta, path = line.split("\t", 1)
            blob, size = meta.split()[2], meta.split()[3]
            if blob in seen:
                continue
            seen.add(blob)
            ext = os.path.splitext(path)[1].lower()
            if ext in DATA_EXT or (size != "-" and int(size) > MAX_BYTES):
                issues.append("history %s: %s  data / large file" % (r[:8], path))
                continue
            if path == "tools/repo_check.py":
                continue
            text = git("cat-file", "-p", blob)
            check_text("history %s: %s" % (r[:8], path), text, a, issues, warns)
    for line in git("log", "--all", "--format=%h %an <%ae> | %s").splitlines():
        for n in a.names:
            if re.search(r"(?<![A-Za-z])%s(?![A-Za-z])" % re.escape(n), line.split("|", 1)[-1], re.I):
                issues.append("commit message %s  real name '%s'" % (line.split()[0], n))
    authors = sorted(set(git("log", "--all", "--format=%an <%ae>").splitlines()))
    return issues, warns, revs, authors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--names", default="", help="comma list of real names that must not appear")
    ap.add_argument("--user", default="", help="your macOS user name (finds /Users/<name> paths)")
    ap.add_argument("--cjk", action="store_true", help="warn about Chinese text (comments / UI strings)")
    ap.add_argument("--history", action="store_true", help="also check every commit in the git history")
    a = ap.parse_args()
    a.names = [n.strip() for n in a.names.split(",") if n.strip()]
    if not os.path.isdir(".git"):
        sys.exit("run this in the repository root (the folder with .git)")

    files, issues, warns, nordic = check_files(a)
    print("files that git would publish: %d" % len(files))
    if a.history:
        hi, hw, revs, authors = check_history(a)
        issues += hi
        warns += hw
        print("commits checked: %d" % len(revs))
        print("commit authors (published with every commit): " + "; ".join(authors))
    if nordic:
        print("\nNordic-licensed files (keep their header, not MIT):")
        for f in nordic:
            print("  " + f)
    if warns:
        print("\nWARNINGS (check by hand):")
        for w in warns:
            print("  " + w)
    if issues:
        print("\nMUST FIX (%d):" % len(issues))
        for i in issues:
            print("  " + i)
        print("\nNOT ready to publish.")
        sys.exit(1)
    print("\nNo blocking problems found. Still look through `git status` and the files yourself.")


if __name__ == "__main__":
    main()
