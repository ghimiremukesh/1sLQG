import Signaling
import Lean.Util.CollectAxioms
import Lean.Elab.Command

open Lean Elab Command

-- Audit every imported project theorem, including its transitive dependencies.
run_cmd do
  let env ← getEnv
  let mut count : Nat := 0
  for (name, ci) in env.constants do
    if !(name.toString.startsWith "Signaling.") then continue
    if let .axiomInfo _ := ci then throwError "Project axiom {name}"
    if let .thmInfo _ := ci then
      let deps ← Lean.collectAxioms name
      for dep in deps do
        unless #[``propext, ``Classical.choice, ``Quot.sound].contains dep do
          throwError "{name} depends on {dep}"
      count := count + 1
  if count == 0 then throwError "No project theorems were found"
  logInfo m!"Checked dependencies of {count} theorem declarations, including generated lemmas."
