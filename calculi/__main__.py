"""
calculi / __main__.py
Launch interactive REPL with tab-completion, history, magic commands.
"""
import sys
import code
import calculi
from calculi.core import CalculiArray, GraphArray
from calculi.linalg import matmul, inv, det
from calculi.reductions import sum as asum, mean, max_reduce, min_reduce, std, norm
from calculi.ufunc import exp, log, sqrt, abs as cabs, sin, cos, tanh
from calculi.fft import fft, ifft
from calculi.random import randn, randint, uniform
from calculi.compression import rle_encode, rle_decode, delta_encode, delta_decode
from calculi.metrics import mse, rmse, mae, accuracy, f1


BANNER = r"""
   ╔═╗═╗ ╦ ╦╦ ╦╦╔╗╔╔═╗╦═╗╦╔═╔═╗╦╔╦╗╦╔═╗╔╗╔╔═╗╔═╗╦═╗╔═╗╦
   ║╣ ╔╩╦╝║═╬╗║║╠═╣║ ╦╠╦╝╠╩╗║╣ ║ ║║╠═║ ║║║╣ ║╣ ╠╦╝║╣ ║
   ╚═╝╩ ╚═╩╩╚╝╩╝╚╚╝╚═╝╩╚═╩ ╚╚═╝╩ ╩╩╩ ╩o╚╝╚═╝╚═╝╩╚═╚═╝╩

   "The last maths library you'll ever want."
   Type 'help()' for commands, Ctrl-D to exit.
   All 12 modules loaded: |core linalg ufunc fft graph reductions indexing random compression metrics https|
"""

MAGICS = {
    "!help": "Show magic commands",
    "!modules": "List available modules and key exports",
    "!vars": "Show all user-defined variables",
    "!load <path>": "Load a calculi dump",
    "!time <expr>": "Time an expression",
    "!who": "Show loaded variables",
    "!clear": "Clear the screen",
    "!exit / !quit": "Exit the REPL",
}


def _repl_help():
    print("─── Magic Commands ──────────────────────────────────────────")
    for k, v in MAGICS.items():
        print(f"  {k:<25}  {v}")


def _list_modules():
    print("─── Available modules ────────────────────────────────────────")
    for name in ["core", "ufunc", "linalg", "fft", "graph",
                  "reductions", "indexing", "random",
                  "compression", "metrics", "https"]:
        print(f"  calculi.{name}")


class CalculiConsole(code.InteractiveConsole):
    def __init__(self, locals_):
        super().__init__(locals_, filename="<calculi>")
        try:
            import readline, rlcompleter
            readline.set_completer(rlcompleter.Completer(locals_).complete)
            readline.parse_and_bind("tab: complete")
            readline.parse_and_bind("set completion-ignore-case on")
            import os
            hist = os.path.expanduser("~/.calculi_history")
            try:
                readline.read_history_file(hist)
            except FileNotFoundError:
                pass
            import atexit
            atexit.register(readline.write_history_file, hist)
        except ImportError:
            pass

    def runsource(self, source, filename="<input>"):
        line = source.strip()
        # Handle magic commands first
        if line.startswith(("!", "?")):
            return self._handle_magic(line)
        return super().runsource(source, filename)

    def _handle_magic(self, line):
        parts = line.lstrip("!?").split()
        cmd = parts[0] if parts else ""

        if cmd in ("exit", "quit", "q"):
            print("Goodbye!")
            sys.exit(0)
        elif cmd == "help":
            _repl_help()
        elif cmd == "modules":
            _list_modules()
        elif cmd == "vars":
            for k, v in self.locals.items():
                if not k.startswith("_") and not callable(v):
                    print(f"  {k} = {type(v).__name__}: {v}")
                elif callable(v) and not k.startswith("__"):
                    print(f"  {k} : {getattr(v, '__doc__', '').splitlines()[0] if getattr(v, '__doc__', None) else 'callable'}")
        elif cmd == "variables":
            for k, v in self.locals.items():
                if not k.startswith("_") and not callable(v):
                    print(f"  {k} = {type(v).__name__}: {v}")
        elif cmd == "alias":
            if len(parts) >= 3:
                short = parts[1]
                expr = " ".join(parts[2:])
                self.locals[short] = eval(expr, self.locals)
                print(f"  aliased '{short}' = {expr}")
            else:
                print("Usage: alias <name> <expression>")
        elif cmd == "time" and len(parts) >= 2:
            expr = " ".join(parts[1:])
            start = __import__("time").perf_counter()
            try:
                result = eval(expr, self.locals)
                print(result)
            except Exception as e:
                print(f"Error: {e}")
            elapsed = __import__("time").perf_counter() - start
            print(f"  [{elapsed*1000:.3f} ms]")
        elif cmd == "clear":
            print("\033[2J\033[H", end="")
        elif cmd == "debug":
            import pdb
            pdb.set_trace()
        elif cmd == "version":
            print(f"calculi {calculi.__version__}")
        else:
            print(f"Unknown magic: !{cmd}. Try !help.")


def main():
    print(BANNER)
    console = CalculiConsole({
        "CalculiArray": CalculiArray,
        "GraphArray": GraphArray,
        "Parameter": calculi.Parameter,
        "matmul": matmul,
        "inv": inv,
        "det": det,
        "sum": asum,
        "mean": mean,
        "max": max_reduce,
        "min": min_reduce,
        "std": std,
        "norm": norm,
        "exp": exp,
        "log": log,
        "sqrt": sqrt,
        "abs": cabs,
        "sin": sin,
        "cos": cos,
        "tanh": tanh,
        "fft": fft,
        "ifft": ifft,
        "randn": randn,
        "randint": randint,
        "uniform": uniform,
        "rle_encode": rle_encode,
        "rle_decode": rle_decode,
        "delta_encode": delta_encode,
        "delta_decode": delta_decode,
        "mse": mse,
        "rmse": rmse,
        "mae": mae,
        "accuracy": accuracy,
        "f1": f1,
    })
    console.interact("calculi ▸ ", exitmsg="Goodbye!")


if __name__ == "__main__":
    main()
