#
#  Copyright © 2024-Present, Arkin Terli. All rights reserved.
#
#  NOTICE:  All information contained herein is, and remains the property of Arkin Terli.
#  The intellectual and technical concepts contained herein are proprietary to Arkin Terli
#  and may be covered by U.S. and Foreign Patents, patents in process, and are protected by
#  trade secret or copyright law. Dissemination of this information or reproduction of this
#  material is strictly forbidden unless prior written permission is obtained from Arkin Terli.

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from urllib.parse import quote


ROOT = Path(__file__).resolve().parent
TIDY_SUMMARY = "AIX clang-tidy summary: "
CHECKS = {
    "clang-format": "Format tracked AIX sources and headers in place.",
    "clang-tidy": "Analyze tracked sources using the selected build's compilation database (default: Release).",
    "clang-tidy-report": "Write warnings and errors from logs/clang-tidy.log to clang-tidy-report.md "
                         "(default: Release). Add --clang-tidy for a fresh scan.",
    "build": "Configure and build the selected configurations.",
    "examples": "Run each shipped example and check its exit status.",
    "sanitizers": "Build and run AIXTests once with AddressSanitizer, independent of --debug and --release.",
    "benchmarks": "Run five short Release benchmarks. Skipped with --debug.",
    "tests": "Run the test suite for each selected configuration.",
}


def parseArgs():
    parser = argparse.ArgumentParser(description="Build, install and verify AIX.")
    commands = parser.add_subparsers(dest="command")
    buildParser = commands.add_parser(
        "build", allow_abbrev=False, help="Configure and build AIX, optionally installing it.",
        description="Requires CMake on PATH. New builds default to -DCMAKE_MAKE_PROGRAM=ninja -G Ninja "
                    "when Ninja is on PATH.",
        epilog='Extra CMake options may follow build_dir, e.g. -DCMAKE_MAKE_PROGRAM=make -G "Unix Makefiles".',
    )
    buildParser.add_argument("build_type", choices=("release", "debug"))
    buildParser.add_argument("build_dir")
    buildParser.add_argument("--install", metavar="PATH", help="Install binaries, library and headers in PATH.")
    for target in ("clean", "clean_externals"):
        clean = commands.add_parser(target, help=f"Run the CMake {target} target.")
        clean.add_argument("build_dir")

    check = commands.add_parser(
        "check", allow_abbrev=False, help="Run pre-release checks.",
        description="Choose --all or combine individual checks. Both Debug and Release are selected by default. "
                    "Without --build, clang-tidy, tests, examples and benchmarks use existing builds.",
        epilog="Example: python3 build.py check --debug --build --tests --dry-run",
    )
    config = check.add_mutually_exclusive_group()
    config.add_argument("--debug", dest="config", action="store_const", const="Debug", help="Check Debug only.")
    config.add_argument("--release", dest="config", action="store_const", const="Release", help="Check Release only.")
    check.add_argument("--all", dest="checks", action="append_const", const="all", help="Run every applicable check.")
    for name, description in CHECKS.items():
        check.add_argument("--" + name, dest="checks", action="append_const", const=name, help=description)
    check.add_argument("--path", metavar="PREFIX", default="cmake-build-",
                       help="Build directory prefix (default: cmake-build-). Relative paths start at the project "
                            "root. Suffixes: debug, release, asan.")
    check.add_argument("--dry-run", action="store_true", help="Show selected checks and paths without making changes.")

    if len(sys.argv) == 1:
        parser.print_help()
        parser.exit()
    if sys.argv[1:] == ["check"]:
        check.print_help()
        check.exit()

    args, options = parser.parse_known_args()
    if args.command == "build":
        # Existing scripts may pass the install directory before the CMake options.
        if options and not options[0].startswith("-"):
            if args.install is not None:
                buildParser.error("Specify the installation directory only once.")
            args.install = options.pop(0)
        if args.install == "":
            buildParser.error("--install requires a nonempty path.")
        args.build_options = options
    elif options:
        parser.error(f"unrecognized arguments: {' '.join(options)}")

    if args.command == "check":
        if not args.checks:
            check.error("Choose --all or at least one check.")
        if "all" in args.checks:
            if len(args.checks) != 1:
                check.error("Choose either --all or individual checks.")
            args.checks = list(CHECKS)
        if not args.path:
            check.error("--path requires a nonempty prefix.")
        jobs = os.environ.get("JOBS") or "6"
        if not re.fullmatch(r"[1-9][0-9]*", jobs):
            check.error("JOBS must be a positive integer.")
        args.jobs = int(jobs)
    return args


def run(command, log=None, cwd=None, timeout=None):
    subprocess.run(command, cwd=cwd, check=True, stdout=log, stderr=subprocess.STDOUT if log else None,
                   timeout=timeout)


def requireCMake():
    project = (ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
    minimum = re.search(r"(?im)^\s*cmake_minimum_required\s*\(\s*VERSION\s+(\d+(?:\.\d+)+)", project)
    if not minimum:
        raise RuntimeError("Cannot determine the required CMake version from CMakeLists.txt.")
    required = minimum.group(1)
    message = f"CMake {required} or newer is required on PATH."
    cmake = shutil.which("cmake")
    if not cmake:
        raise RuntimeError(f"Cannot find cmake. {message}")
    try:
        output = subprocess.check_output([cmake, "--version"], text=True, errors="replace", stderr=subprocess.STDOUT)
    except (OSError, subprocess.CalledProcessError) as error:
        raise RuntimeError(f"{message} Could not run cmake --version: {error}") from error
    version = re.search(r"^cmake version (\d+(?:\.\d+)+)", output, re.MULTILINE)
    if not version:
        raise RuntimeError(f"{message} Cannot determine the version of {cmake}.")
    found = version.group(1)
    if tuple(map(int, found.split("."))) < tuple(map(int, required.split("."))):
        raise RuntimeError(f"{message} Found {found} at {cmake}.")


def generatorOptions(buildDir, options):
    # An existing build tree must keep its generator. Respect explicit generators and presets.
    if (Path(buildDir) / "CMakeCache.txt").is_file() or os.environ.get("CMAKE_GENERATOR"):
        return []
    if any(option.startswith(("-G", "--preset")) for option in options):
        return []

    # CMake accepts both -DNAME=value and -D NAME:TYPE=value. The last definition wins.
    for option in reversed(options):
        if re.match(r"(?:-D)?CMAKE_MAKE_PROGRAM(?::\w+)?=", option):
            program = Path(option.partition("=")[2]).name.lower()
            return ["-G", "Ninja"] if program in ("ninja", "ninja.exe") else []
    return ["-DCMAKE_MAKE_PROGRAM=ninja", "-G", "Ninja"] if shutil.which("ninja") else []


def build(buildDir, buildType, jobs, options, target=None, log=None):
    defaults = generatorOptions(buildDir, options)
    run(["cmake", "-S", ROOT, "-B", buildDir, f"-DCMAKE_BUILD_TYPE={buildType}",
         "-DAIX_BUILD_EXAMPLES=ON", "-DAIX_BUILD_TESTS=ON", "-DAIX_BUILD_STATIC=ON", *defaults, *options], log)
    command = ["cmake", "--build", buildDir, "--parallel", str(jobs)]
    if target:
        command.extend(["--target", target])
    run(command, log)


def clangTool(name):
    variable = name.upper().replace("-", "_")
    tool = os.environ.get(variable) or shutil.which(name)
    if tool:
        return tool
    if sys.platform == "darwin":
        if shutil.which("xcrun"):
            result = subprocess.run(["xcrun", "--find", name], capture_output=True, text=True)
            if result.returncode == 0:
                return result.stdout.strip()
        folders = [Path("/opt/homebrew/opt/llvm/bin"), Path("/usr/local/opt/llvm/bin")]
        folders.extend(Path("/Applications/CLion.app/Contents/bin/clang/mac").glob("*/bin"))
        for folder in folders:
            if os.access(folder / name, os.X_OK):
                return folder / name
    raise RuntimeError(f"Cannot find {name}. Set {variable} to its executable.")


def trackedSources(log):
    extensions = (".cpp", ".cc", ".cxx", ".mm", ".h", ".hpp", ".hxx", ".inl")
    listing = subprocess.check_output(["git", "ls-files", "-z", "--", "Targets"], cwd=ROOT, stderr=log)
    sources = [name for name in os.fsdecode(listing).split("\0") if name.endswith(extensions)]
    if not sources:
        raise RuntimeError("No tracked AIX sources found under Targets/.")
    return sources


def formatSources(style, log):
    run([clangTool("clang-format"), "-i", f"--style=file:{style}", "--fail-on-incomplete-format",
         *trackedSources(log)], log, cwd=ROOT)


def tidySources(buildDir, jobs, log):
    database = buildDir / "compile_commands.json"
    if not database.is_file():
        raise RuntimeError(f"Missing {database}. Include --build to create it.")
    # Only scan tracked translation units enabled on this platform. Headers are checked via includes.
    entries = json.loads(database.read_text(encoding="utf-8"))
    try:
        compiled = {(ROOT / entry["directory"] / entry["file"]).resolve() for entry in entries}
    except (KeyError, TypeError) as error:
        raise ValueError(f"Invalid compilation database: {database}") from error
    tracked = trackedSources(log)
    sources = [name for name in tracked if ROOT / name in compiled]
    if not sources:
        raise RuntimeError(f"No tracked AIX sources in {database}.")

    command = [clangTool("clang-tidy"), f"--config-file={ROOT / '.clang-tidy'}"]
    run([*command, "--verify-config"], log, cwd=ROOT)
    version = subprocess.check_output([command[0], "--version"], cwd=ROOT, text=True, stderr=log)
    checks = subprocess.check_output([*command, "--list-checks"], cwd=ROOT, text=True, stderr=log)
    command.extend(["-p", buildDir, "--use-color=false", "--extra-arg=-H"])
    if sys.platform == "darwin":
        # Standalone clang-tidy needs the Apple SDK and compiler-provided headers.
        sdk = subprocess.check_output(["xcrun", "--sdk", "macosx", "--show-sdk-path"], text=True, stderr=log)
        resources = subprocess.check_output(["xcrun", "clang++", "-print-resource-dir"], text=True, stderr=log)
        command.extend(["--extra-arg=-isysroot", f"--extra-arg={sdk.strip()}",
                        f"--extra-arg=-resource-dir={resources.strip()}"])

    def analyze(source):
        return subprocess.run([*command, source], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, errors="replace")

    # Keep header coverage from -H without filling the diagnostics log with system includes.
    headers = {ROOT / name for name in tracked if name.endswith((".h", ".hpp", ".hxx"))}
    included = set()
    include = re.compile(r"^\.+ (.+)$")
    print(f"AIX clang-tidy scan: {len(sources)} translation units", file=log)
    failures = []
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for source, result in zip(sources, pool.map(analyze, sources)):
            print(f"\n{source}", file=log)
            for line in result.stdout.splitlines():
                match = include.match(line)
                if not match:
                    print(line, file=log)
                elif not match[1].startswith("/") or "/Targets/" in match[1]:
                    included.add((buildDir / match[1]).resolve())
            if result.returncode:
                failures.append(source)

    # A saved log must be enough to reproduce the report without the build tree or Clang.
    summary = {
        "version": next((line.strip() for line in version.splitlines() if "version" in line), "clang-tidy"),
        "checks": sum(line.startswith("    ") for line in checks.splitlines()),
        "database": os.path.relpath(database, ROOT),
        "headers": len(headers),
        "missing": sorted(p.relative_to(ROOT).as_posix() for p in headers - included),
        "failed_sources": failures,
    }
    print(TIDY_SUMMARY + json.dumps(summary), file=log)
    return len(failures)


def readTidyLog(tidyLog, buildDir):
    if not tidyLog.is_file():
        raise RuntimeError(f"Missing {tidyLog}. Run --clang-tidy first.")
    text = tidyLog.read_text(encoding="utf-8", errors="replace")
    diagnostic = re.compile(r"^(?:(.+?):(\d+):(\d+): |clang(?:\+\+|-tidy)?: )?"
                            r"(warning|error|fatal error|note): (.*?)(?: \[([\w.,-]+)\])?$")
    targets = ROOT / "Targets"
    excluded = {targets / "AIXExamples" / name for name in ("TinyLLM", "GPT2App")}
    findings = defaultdict(dict)
    sources = set()
    source = None
    summary = None
    current = None
    occurrences = 0
    for line in text.splitlines():
        if line.startswith(TIDY_SUMMARY):
            summary = json.loads(line[len(TIDY_SUMMARY):])
            fields = {"version": str, "checks": int, "database": str, "headers": int, "missing": list}
            if not isinstance(summary, dict) or any(not isinstance(summary.get(k), t) for k, t in fields.items()):
                raise RuntimeError(f"Invalid scan summary in {tidyLog}. Run --clang-tidy again.")
            failed = summary.setdefault("failed_sources", [])
            if not isinstance(failed, list) or any(not isinstance(p, str) or p not in sources for p in failed):
                raise RuntimeError(f"Invalid failed sources in {tidyLog}. Run --clang-tidy again.")
            continue
        if re.fullmatch(r"(?:\./)?Targets/.*\.(cpp|cc|cxx|mm)", line):
            source = line
            sources.add(source)
            current = None
            continue
        match = diagnostic.match(line)
        if not match:
            continue
        name, row, col, level, message, check = match.groups()
        if level != "note":
            current = None
        # Driver errors may only identify the translation unit being processed.
        if not name and not source:
            continue
        path = Path(name or source)
        directory = ROOT if path.parts[:1] == ("Targets",) else buildDir
        path = (directory / path).resolve()
        if targets not in path.parents or not excluded.isdisjoint(path.parents):
            continue
        if level == "error" and check and check.endswith(",-warnings-as-errors"):
            level = "error (warning treated as error)"
            check = check.rsplit(",", 1)[0]
        item = (path.relative_to(ROOT).as_posix(), int(row or 0), int(col or 0), level,
                message.replace(str(ROOT) + "/", ""))
        if level != "note":
            occurrences += 1
            current = findings[check or "compiler"].setdefault(item, {})
        elif current is not None:
            current[item] = None

    # Older failed scans ended with a failure count instead of a summary.
    failure = re.search(r"^clang-tidy failed for (\d+) source\(s\)\.\s*\Z", text, re.MULTILINE)
    failures = len(summary["failed_sources"]) if summary else 0
    if failure:
        failures = int(failure[1])
    scan = re.search(r"^AIX clang-tidy scan: (\d+) translation units$", text, re.MULTILINE)
    complete = scan and int(scan[1]) == len(sources) and (summary or failures)
    if (not sources and not occurrences) or ("AIX clang-tidy scan:" in text and not complete):
        raise RuntimeError(f"Empty or incomplete {tidyLog}. Run --clang-tidy first.")
    return findings, occurrences, len(sources), summary, failures


def writeTidyReport(tidyLog, buildDir, output, log):
    findings, occurrences, units, summary, failures = readTidyLog(tidyLog, buildDir)

    def anchor(check):
        return re.sub(r"[^a-z0-9_-]", "", check.lower())

    def render(item):
        path, row, col, level, message = item
        location = f"[{path}:{row}:{col}]({quote(path)}#L{row})" if row else f"[{path}]({quote(path)})"
        return f"{level.capitalize()}: {location} — `` {message} ``"

    files = set()
    checks = defaultdict(Counter)
    directories = defaultdict(Counter)
    for check, group in findings.items():
        for path, _, _, level, _ in group:
            files.add(path)
            kind = "warning" if level == "warning" else "error"
            checks[check][kind] += 1
            directories["/".join(Path(path).parent.parts[:2])][kind] += 1
    totals = sum(checks.values(), Counter())
    status = "Failed" if failures or totals["error"] else "Pass"
    order = sorted(findings, key=lambda name: (-len(findings[name]), name))
    runTime = datetime.fromtimestamp(tidyLog.stat().st_mtime).astimezone()
    report = [
        "# AIX clang-tidy report", "",
        f"**Scan: {status}** · **Distinct warnings: {totals['warning']:,}** · "
        f"**Distinct errors: {totals['error']:,}** · **Files with findings: {len(files)}** · "
        f"**Translation units checked: {units or 'unknown'}**. No fixes were applied.", "",
        f"- Run: {runTime:%Y-%m-%d %H:%M %Z}" + (f", {summary['version']}." if summary else "."),
    ]
    if summary:
        report += [
            f"- Scope: `Targets/` sources listed in `{summary['database']}`, excluding temporary examples. "
            "Only code active in this build was checked.",
            f"- Configuration: {summary['checks']} checks enabled by [`.clang-tidy`](.clang-tidy).",
            f"- Header coverage: {summary['headers'] - len(summary['missing'])} of {summary['headers']} "
            "project headers encountered during preprocessing.",
        ]
        report.extend(f"  - Header outside the scan: `{path}`" for path in summary["missing"])
    if failures:
        report.append(f"- Failed translation units: {failures}.")
        if summary:
            report.extend(f"  - [{path}]({quote(path)})" for path in summary["failed_sources"])
    report.append(f"- Diagnostic occurrences: {occurrences:,}, grouped by file, line, column, severity, check, "
                  "and message. Notes are listed separately under their findings.")

    priority = [c for c in order if c.startswith(("clang-analyzer-core.", "clang-analyzer-cplusplus."))]
    if priority:
        report += ["", "## Findings to review first", ""]
        for check in priority:
            report.append(f"- [{check}](#{anchor(check)}): {len(findings[check])}")

    report += ["", "## Summary by check", "", "| Check | Warnings | Errors | Files |", "| --- | ---: | ---: | ---: |"]
    for check in order:
        group = findings[check]
        counts = checks[check]
        report.append(f"| [{check}](#{anchor(check)}) | {counts['warning']} | {counts['error']} | "
                      f"{len({item[0] for item in group})} |")
    report += ["", "## Summary by directory", "", "| Directory | Warnings | Errors |", "| --- | ---: | ---: |"]
    for directory, counts in sorted(directories.items()):
        report.append(f"| `{directory}` | {counts['warning']} | {counts['error']} |")
    for check in order:
        report += ["", f"## {check}", "", "[Back to summary](#summary-by-check)", ""]
        for item, notes in sorted(findings[check].items()):
            report.append("- " + render(item))
            report.extend("  - " + render(note) for note in notes)

    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / output.name
        staged.write_text("\n".join(report) + "\n", encoding="utf-8")
        staged.replace(output)
    print(f"Wrote {output}. Scan: {status}. Distinct warnings: {totals['warning']}. "
          f"Distinct errors: {totals['error']}. Files with findings: {len(files)}.", file=log)


def runTests(buildDir, log):
    run([buildDir / "Targets/AIXTests/AIXTests"], log, cwd=buildDir)


def runExample(executable, buildDir, log):
    if not executable.is_file():
        raise RuntimeError(f"Missing {executable}. Include --build to build the examples.")
    run([executable], log, cwd=buildDir, timeout=120)


def smokeBenchmarks(buildDir, log):
    # AIXBenchmarks can succeed with zero matches. Require fresh results for every small case.
    output = buildDir / "benchmark-smoke.yaml"
    output.write_text("")
    run([buildDir / "Targets/AIXBenchmarks/AIXBenchmarks", "save", f"--file={output}",
         "--device=Ref", "--filter=*_f32_10", "--wc=1", "--sc=1", "--ic=1"], log, cwd=ROOT)
    keys = {line.strip() for line in output.read_text().splitlines()}
    for name in ("tensor_matmul", "tensor_transpose", "device_matmul", "device_transpose", "model_xor"):
        if f"{name}_f32_10:" not in keys:
            raise RuntimeError(f"Missing benchmark result: {name}_f32_10")


def runChecks(args):
    prefix = args.path if args.path.endswith(("-", "/", os.sep)) else args.path + "-"
    configs = (args.config,) if args.config else ("Debug", "Release")
    buildDirs = {config: ROOT / (prefix + config.lower()) for config in configs}
    # Run the Clang checks once, using Release when both configurations are selected.
    clangConfig = args.config or "Release"
    clangDir = buildDirs[clangConfig]
    clangLogs = clangDir / "logs"
    logDirs = []
    reportPaths = []
    if args.dry_run:
        print("Dry run: selected checks and paths\n")

    failed = False

    def check(label, logPath, action, path, *params, ready=True):
        nonlocal failed
        print(f"{label:<36}", end="", flush=True)
        if args.dry_run:
            print(path)
            return True
        try:
            if logPath.parent not in logDirs:
                logPath.parent.mkdir(parents=True, exist_ok=True)
                logDirs.append(logPath.parent)
            log = logPath.open("w", encoding="utf-8")
        except OSError as error:
            print(f"Failed (cannot write {logPath}: {error})")
            failed = True
            return False
        with log:
            try:
                if not ready:
                    raise RuntimeError("Required check failed.")
                action(path, *params, log=log)
            except (OSError, subprocess.SubprocessError, RuntimeError, ValueError) as error:
                print(error, file=log)
                print(f"Failed (see {logPath})")
                if isinstance(error, RuntimeError):
                    print(f"  {error}")
                failed = True
                return False
        print("Pass")
        return True

    if "clang-format" in args.checks:
        check("clang-format", clangLogs / "clang-format.log", formatSources, ROOT / ".clang-format")

    options = ["-DCMAKE_EXPORT_COMPILE_COMMANDS=ON"]
    # Reuse existing builds unless requested. A failed rebuild must block stale artifacts.
    buildReady = dict.fromkeys(configs, True)
    if "build" in args.checks:
        for config, directory in buildDirs.items():
            buildReady[config] = check(f"{config} build", directory / "logs/build.log", build, directory,
                                       config, args.jobs, options)
    tidyLog = clangLogs / "clang-tidy.log"
    tidyReady = "clang-tidy" not in args.checks
    if "clang-tidy" in args.checks:
        def scan(directory, log):
            nonlocal tidyReady
            failures = tidySources(directory, args.jobs, log)
            # A completed scan can be reported even when its diagnostics fail the check.
            tidyReady = True
            if failures:
                raise RuntimeError(f"clang-tidy failed for {failures} source(s).")

        passed = check("clang-tidy", tidyLog, scan, clangDir, ready=buildReady[clangConfig])
        if passed and not args.dry_run and ": warning:" in tidyLog.read_text(errors="replace"):
            print(f"  Non-fatal warnings: {tidyLog}")
    if "clang-tidy-report" in args.checks:
        output = ROOT / "clang-tidy-report.md"
        if check("clang-tidy-report", clangLogs / "clang-tidy-report.log", writeTidyReport,
                 tidyLog, clangDir, output, ready=tidyReady):
            reportPaths.append(output)
    if "tests" in args.checks:
        for config, directory in buildDirs.items():
            check(f"{config} tests", directory / "logs/tests.log", runTests, directory, ready=buildReady[config])
    if "examples" in args.checks:
        # Match the standalone examples and platform gate in CMakeLists.txt.
        examples = ["XORApp", "XORLayerApp", "XORSequentialApp"]
        if sys.platform == "darwin" and platform.machine() == "arm64":
            examples.extend(["XORMetalApp", "CustomOpApp"])
        for config, directory in buildDirs.items():
            for name in examples:
                executable = directory / "Targets/AIXExamples" / name / name
                if os.name == "nt":
                    executable = executable.with_suffix(".exe")
                check(f"{config} example {name}", directory / "logs" / f"example-{name}.log",
                      runExample, executable, directory, ready=buildReady[config])
    if "benchmarks" in args.checks:
        if "Release" in buildDirs:
            release = buildDirs["Release"]
            check("Release AIXBenchmarks smoke", release / "logs/benchmarks.log", smokeBenchmarks, release,
                  ready=buildReady["Release"])
        else:
            print(f"{'AIXBenchmarks smoke':<36}Skipped (Release only)")
    if "sanitizers" in args.checks:
        directory = ROOT / (prefix + "asan")
        logs = directory / "logs"
        ready = check("AddressSanitizer build", logs / "build.log", build, directory,
                      "ASan", args.jobs, options, "AIXTests")
        check("AddressSanitizer tests", logs / "tests.log", runTests, directory, ready=ready)
    if logDirs or reportPaths:
        print()
    if logDirs:
        print("Check logs:", *logDirs, sep="\n  ")
    if reportPaths:
        print("Check reports:", *reportPaths, sep="\n  ")
    return int(failed)


def main():
    args = parseArgs()
    if args.command == "check":
        if not args.dry_run and ("build" in args.checks or "sanitizers" in args.checks):
            requireCMake()
            # Checks need a single-configuration generator that exports compile_commands.json.
            if os.environ.get("CMAKE_GENERATOR") in ("Xcode", "Ninja Multi-Config"):
                os.environ["CMAKE_GENERATOR"] = "Ninja" if shutil.which("ninja") else "Unix Makefiles"
        return runChecks(args)
    requireCMake()
    if args.command == "build":
        target = None
        if args.install:
            args.build_options.append(f"-DCMAKE_INSTALL_PREFIX={args.install}")
            target = "install"
        build(args.build_dir, args.build_type, os.cpu_count() or 1, args.build_options, target=target)
    else:
        run(["cmake", "--build", args.build_dir, "--target", args.command])
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, subprocess.CalledProcessError, RuntimeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        sys.exit(1)
