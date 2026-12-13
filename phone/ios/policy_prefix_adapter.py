"""Opt-in, process-local causal-prefix adapter for the author StARformer.

This module does not import or control WDA and does not change the author
checkout.  Only the positional embedding's declared table size is changed in
an isolated clone of the author class.  This preserves all checkpoint scopes
and lets short causal prefixes reuse the original full-length position table.
It is not installed in the live runner until independently approved.
"""

from __future__ import annotations

import ast
import hashlib
import inspect
import sys
import textwrap
import types
from typing import Any, Sequence


PREFIX_BUCKETS = (2, 4, 8, 16, 32, 50)


def prefix_bucket(history_steps: int, original_steps: int,
                  buckets: Sequence[int] = PREFIX_BUCKETS) -> int:
  if (isinstance(history_steps, bool) or isinstance(original_steps, bool) or
      not isinstance(history_steps, int) or not isinstance(original_steps, int) or
      not 1 <= history_steps <= original_steps):
    raise ValueError("history_steps must be an integer in [1, original_steps]")
  if not buckets or any(isinstance(value, bool) or not isinstance(value, int) or
                        value < 1 for value in buckets):
    raise ValueError("prefix buckets must be positive integers")
  choices = sorted({value for value in buckets if value <= original_steps} |
                   {original_steps})
  return next(value for value in choices if value >= history_steps)


def _fixed_position_class_ast(source: str) -> ast.Module:
  """Fail closed unless exactly the audited position declaration is present."""
  tree = ast.parse(textwrap.dedent(source))
  if (len(tree.body) != 1 or not isinstance(tree.body[0], ast.ClassDef) or
      tree.body[0].name != "StARformer"):
    raise ValueError("expected exactly the author StARformer class")
  replacements = 0
  for method in tree.body[0].body:
    if not isinstance(method, ast.FunctionDef) or method.name != "__call__":
      continue
    for node in ast.walk(method):
      if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and
              isinstance(node.func.value, ast.Name) and node.func.value.id == "nn" and
              node.func.attr == "Embed" and node.args):
        continue
      argument = node.args[0]
      if not (isinstance(argument, ast.BinOp) and isinstance(argument.op, ast.Mult) and
              isinstance(argument.left, ast.Constant) and argument.left.value == 2 and
              isinstance(argument.right, ast.Name) and argument.right.id == "N"):
        continue
      node.args[0] = ast.copy_location(
        ast.BinOp(left=ast.Constant(value=2), op=ast.Mult(),
                  right=ast.Attribute(value=ast.Name(id="cfg", ctx=ast.Load()),
                                      attr="n_step", ctx=ast.Load())), argument)
      replacements += 1
  if replacements != 1:
    raise ValueError(f"expected one audited positional Embed declaration, got {replacements}")
  return ast.fix_missing_locations(tree)


def clone_prefix_model(author_model: Any) -> Any:
  """Return a separate model with identical scopes and fixed position rows.

  No author class, global, Flax Embed implementation, config, or parameter tree
  is modified.  The clone shares the caller's immutable inference config.
  """
  author_class = type(author_model)
  author_module = sys.modules.get(author_class.__module__)
  if author_module is None or author_class.__name__ != "StARformer":
    raise ValueError("expected an imported author StARformer model")
  source = inspect.getsource(author_class)
  tree = _fixed_position_class_ast(source)
  module_name = "_katacr_causal_prefix_" + hashlib.sha256(source.encode()).hexdigest()[:16]
  isolated = types.ModuleType(module_name)
  isolated.__dict__.update(author_module.__dict__)
  isolated.__name__ = module_name
  isolated.__file__ = __file__
  # Flax inspects the defining module while decorating the cloned class.
  sys.modules[module_name] = isolated
  exec(compile(tree, __file__, "exec"), isolated.__dict__)
  return isolated.StARformer(author_model.cfg)


def slice_prefix_inputs(states: dict, actions: dict, rtgs: Any, timesteps: Any,
                        steps: int) -> tuple:
  """Slice only the padded future tail, retaining every real history step."""
  if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
    raise ValueError("steps must be a positive integer")
  values = [*states.values(), *actions.values(), rtgs, timesteps]
  if any(not hasattr(value, "shape") or len(value.shape) < 2 or
         value.shape[1] < steps for value in values):
    raise ValueError("every input must have a batch and sufficient time dimension")
  return ({key: value[:, :steps] for key, value in states.items()},
          {key: value[:, :steps] for key, value in actions.items()},
          rtgs[:, :steps], timesteps[:, :steps])
