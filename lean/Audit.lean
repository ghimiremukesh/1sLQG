import Signaling
import Lean.Util.CollectAxioms
import Lean.Elab.Command

open Lean Elab Command

-- Inspect all declarations owned by a project module, including private
-- helpers and declarations outside the usual namespace.
run_cmd do
  let env ← getEnv
  let mut theorems : Nat := 0
  let mut total : Nat := 0
  for (name, ci) in env.constants do
    let some idx := env.getModuleIdxFor? name | continue
    let origin := env.header.moduleNames[idx.toNat]!
    unless (`Signaling).isPrefixOf origin do continue
    if let .axiomInfo _ := ci then throwError "Project axiom {name}"
    for dep in ← Lean.collectAxioms name do
      unless #[``propext, ``Classical.choice, ``Quot.sound].contains dep do
        throwError "{name} depends on {dep}"
    total := total + 1
    if let .thmInfo _ := ci then theorems := theorems + 1
  if theorems == 0 then throwError "No project theorems were found"
  logInfo m!"Checked {total} declarations, including {theorems} theorems and generated lemmas."
