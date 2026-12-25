# Sandbox

HoneLLM runs Python that a language model wrote. This page says what is done about that and what is not.

> Model-written code runs in a separate process with a time limit, a memory limit, a temporary folder and, where the system offers it, no network and no access to your home folder. This is a safety measure against mistakes in a research demo. It is not a security boundary, and it will not stop code that is written to attack your machine. Do not point it at a model or a prompt you do not trust. If you need real isolation, run it in a virtual machine.

## What it is for

A small model that means no harm but writes a loop that never ends, fills the memory, deletes the wrong file or calls a server. Not an author who wants to break out.

## What every run gets

- A new temporary folder as working directory and home, removed afterwards
- Python started with `-I -S -B` and a short fixed environment, so no tokens or paths from the parent
- Its own process group, killed as a whole on timeout
- Limits on CPU time, file size (5 MB), open files (64) and memory (512 MB unless the caller sets another value)
- Output cut to 4 KB

## What the platform layer adds

| | macOS `sandbox-exec` | Linux `bwrap` | Linux `unshare` | No layer |
| --- | --- | --- | --- | --- |
| Endless loop, too much memory | stopped | stopped | stopped | stopped |
| Parent's environment | hidden | hidden | hidden | hidden |
| Exit before the tests, fake success line | not a pass | not a pass | not a pass | not a pass |
| Network | blocked | blocked | blocked | **open** |
| Child that outlives the run | blocked | killed | killed | **survives** |
| Write outside the folder | blocked | blocked | **possible** | **possible** |
| Read your files | home blocked | not visible | **possible** | **possible** |
| Start other programs | blocked | see below | see below | see below |

`honellm.probes` tries each row with a harmless snippet, and the tests run the same probes. On Linux new processes are refused by a process limit, which the system does not apply to root.

Many hosted Linux machines are containers themselves and block both `bwrap` and `unshare`. Then only the last column applies, so use a throwaway machine without credentials and without network access.

The best layer that really works is picked by trying it. If one is missing or blocked, a warning is logged.

## When no layer works

Nothing is run. `sandbox.run` raises `NoIsolation`, and so does everything built on it. This is the default everywhere, also in the app.

Running with time and memory limits only has to be asked for, in one of two ways:

- the flag `--allow-no-isolation` of the command that runs code
- the environment variable `HONELLM_ALLOW_NO_ISOLATION=1` (no other value counts)

A `SANDBOX MISSING` warning is still logged, and the last column of the table applies. Use it only on a throwaway machine without network access and without credentials. The layer that was used, or `none`, is written to every result.

## How a pass is decided

The exit code is never trusted. The tests and a random token made for that run go to the child through a pipe, not through a file or the command line. The child reports each test on a second pipe, every line starts with the token, and the last line is written only after the last test. A run passes only if every test was reported as passed and that last line arrived. Code that exits early, or prints something that looks like success, does not pass.

## Limits that stay open

- **Code that sets out to cheat can.** The answer and its tests share one Python process, so an answer that inspects the interpreter can find the token or the tests, and one that returns an object equal to everything passes `==`. This design stops accidents, not a deliberate cheat.
- macOS does not enforce a memory limit on a process, so the group's memory is polled. It can pass the limit for about 10 milliseconds before the run is killed.
- On macOS, files outside the home folder, `/Volumes` and the temporary folders can still be read, for example `/etc` and `/Applications`.
- Apple marks `sandbox-exec` as deprecated. A later macOS may remove it, and the fallback is then "no layer".
- `unshare` leaves files unprotected.
- Nothing here defends against a bug in the kernel or in Python.
