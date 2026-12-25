"""Reject code that has no place in a feature, before it runs.

This finds mistakes and simple misuse. It is not a security boundary, because Python has many ways around such a list. The sandbox is the boundary.
"""

import ast

MODULES = {"math", "numpy", "scipy"}
SUBMODULES = {
    "numpy.fft", "numpy.linalg", "scipy.fft", "scipy.interpolate", "scipy.linalg", "scipy.ndimage", "scipy.signal", "scipy.special",
    "scipy.stats",
}  # fmt: skip
BUILTINS = {
    "abs", "all", "any", "bool", "dict", "divmod", "enumerate", "print", "filter", "float", "int", "len", "list", "map", "max", "min", "pow", "range",
    "reversed", "round", "set", "slice", "sorted", "str", "sum", "tuple", "zip", "isinstance", "complex", "frozenset", "ArithmeticError",
    "Exception", "FloatingPointError", "IndexError", "ValueError", "ZeroDivisionError", "RuntimeError", "TypeError",
}  # fmt: skip
# Names inside NumPy and SciPy that reach files, other languages or the interpreter
FORBIDDEN = {
    "os", "sys", "io", "subprocess", "shutil", "socket", "ctypes", "ctypeslib", "importlib", "builtins", "warnings", "inspect", "pickle",
    "pathlib", "threading", "multiprocessing", "lib", "f2py", "testing", "distutils", "core", "compat", "load", "loads", "save", "savez",
    "savez_compressed", "savetxt", "loadtxt", "genfromtxt", "fromfile", "tofile", "dump", "dumps", "memmap", "fromregex", "DataSource",
    "open_memmap", "format", "format_map", "LowLevelCallable", "seterrcall", "setbufsize", "show_config", "show_runtime", "info",
}  # fmt: skip
STATEMENTS = (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.Assign, ast.AnnAssign)


def problems(code):
    """What is wrong with the code, as a list of sentences. An empty list means that it may run in the sandbox."""
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError) as error:
        return [f"The code cannot be read: {error}."]
    found = []

    def add(node, text):
        found.append(f"Line {node.lineno}: {text}")

    for node in tree.body:
        is_docstring = isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
        if not isinstance(node, STATEMENTS) and not is_docstring:
            add(node, "only imports, constants and functions may stand outside a function.")
    known = {name.id for name in ast.walk(tree) if isinstance(name, ast.Name) and isinstance(name.ctx, ast.Store)}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name not in MODULES | SUBMODULES:
                    add(node, f"{alias.name} may not be imported. Use NumPy and SciPy.")
                known.add((alias.asname or alias.name).split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if node.level or node.module not in MODULES | SUBMODULES:
                add(node, f"{node.module} may not be imported. Use NumPy and SciPy.")
            for alias in node.names:
                if alias.name in FORBIDDEN or alias.name.startswith("_") or alias.name == "*":
                    add(node, f"{alias.name} may not be imported.")
                known.add(alias.asname or alias.name)
        elif isinstance(node, (ast.FunctionDef, ast.Lambda)):
            if isinstance(node, ast.FunctionDef):
                known.add(node.name)
                if node.decorator_list:
                    add(node, "decorators are not allowed.")
            arguments = node.args
            every = arguments.posonlyargs + arguments.args + arguments.kwonlyargs
            known.update(argument.arg for argument in every + [arguments.vararg, arguments.kwarg] if argument)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            known.add(node.name)
        elif isinstance(node, ast.Attribute) and (node.attr in FORBIDDEN or node.attr.startswith("_")):
            add(node, f".{node.attr} may not be used.")
        elif isinstance(node, (ast.ClassDef, ast.AsyncFunctionDef, ast.Global, ast.Nonlocal, ast.With, ast.Await)):
            add(node, f"{type(node).__name__} is not allowed. A feature may not keep anything between windows.")
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id not in known | BUILTINS:
            add(node, f"{node.id} is not defined or not allowed.")
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            add(node, f"{node.id} may not be used.")
    return found
