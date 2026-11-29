/-
A tiny tactic REPL: one JSON request per line on stdin, one JSON response per line on stdout.

  {"cmd":"start","preamble":"...","stmt":"theorem foo ..."}
      -> {"ok":true,"sid":0,"state":"<goals>","done":false}
  {"cmd":"step","sid":0,"tactic":"simp"}
      -> {"ok":true,"sid":1,"state":"<goals>","done":false}   or   {"ok":false,"error":"..."}
  {"cmd":"reset"}  forget all saved states
  {"cmd":"quit"}

Every proof state gets a number ("sid") and is never modified, so a search can
branch from any earlier state for free. The modules given on the command line
(default: Mathlib.Tactic) are imported once at startup.

Trimmed from lean_pretrain/src/lean_pretrain/lean/TacticRepl.lean (no head-goal focusing).
The goal pretty-printing options match the ones used to extract the training data.
-/
import Lean

open Lean Elab Meta Tactic

namespace LeanRepl

structure SavedState where
  ci : ContextInfo
  mctx : MetavarContext
  goals : List MVarId
  rootGoal : MVarId

def ppGoals (ci : ContextInfo) (mctx : MetavarContext) (goals : List MVarId) : IO String := do
  if goals.isEmpty then
    return "no goals"
  let opts := ci.options
    |>.setBool `pp.unicode.fun true
    |>.setBool `pp.mvars.anonymous false
    |>.setBool `pp.proofs false
    |>.set `pp.maxSteps (2000 : Nat)
  let ci' : ContextInfo := { ci with mctx := mctx, options := opts }
  let shown := goals.take 6
  let mut parts : Array String := #[]
  for g in shown do
    let s ← try
      ci'.runMetaM {} do
        let fmt ← Meta.ppGoal g
        return fmt.pretty 100
    catch _ =>
      return "<pp_error>"
    parts := parts.push s
  if goals.length > 6 then
    parts := parts.push s!"... ({goals.length - 6} more goals)"
  let joined := String.intercalate "\n\n" parts.toList
  if joined.length > 4000 then
    return (joined.take 4000).toString ++ "\n... <truncated>"
  else
    return joined

/-- Find the first TacticInfo with non-empty goalsBefore inside a `by sorry` theorem stub. -/
partial def findFirstTacticGoal (ci? : Option ContextInfo) (t : InfoTree) :
    Option (ContextInfo × MetavarContext × List MVarId) :=
  match t with
  | .context pctx child => findFirstTacticGoal (pctx.mergeIntoOuter? ci?) child
  | .hole _ => none
  | .node info children =>
    let here :=
      match ci?, info with
      | some ci, .ofTacticInfo ti =>
        if !ti.goalsBefore.isEmpty then
          some (ci, ti.mctxBefore, ti.goalsBefore)
        else none
      | _, _ => none
    match here with
    | some found => some found
    | none =>
      children.toList.findSome? (findFirstTacticGoal ci?)

/-- Elaborate `preamble` + `stmt := by sorry` on top of `baseEnv` and capture the
    initial goal (the place where the `sorry` tactic would run). -/
def startTheorem (baseEnv : Environment) (preamble : String) (stmt : String) :
    IO (Except String SavedState) := do
  let preClean := preamble.trimAscii.toString
  let src := (if preClean.isEmpty then "" else preClean ++ "\n\n") ++ stmt ++ " := by sorry\n"
  let inputCtx := Parser.mkInputContext src "<repl>"
  let opts : Options := Options.empty
    |>.setBool `Elab.async false
    |>.setBool `linter.unusedVariables false
  let mut cmdState := Command.mkState baseEnv {} opts
  cmdState := { cmdState with infoState.enabled := true }
  let mut parserState : Parser.ModuleParserState := {}
  let mut errMsg : Option String := none
  -- The environment before the last command (the theorem itself). Tactics must run in
  -- this one: after `theorem target ... := by sorry`, `target` exists and would let the
  -- model prove the theorem by citing it.
  let mut envBeforeStmt := cmdState.env

  repeat
    let (stx, nextParserState, nextMessages) :=
      Parser.parseCommand inputCtx { env := cmdState.env, options := opts } parserState cmdState.messages
    cmdState := { cmdState with messages := nextMessages }
    parserState := nextParserState
    if Parser.isTerminalCommand stx then
      break
    let cmdCtx : Command.Context := {
      fileName := "<repl>"
      fileMap := inputCtx.fileMap
      snap? := none
      cancelTk? := none
    }
    envBeforeStmt := cmdState.env
    match ← ((Command.elabCommandTopLevel stx).run cmdCtx |>.run cmdState).toIO' with
    | .ok ((), nextCmdState) =>
      cmdState := nextCmdState
    | .error e =>
      errMsg := some (← e.toMessageData.toString)
      break
    if cmdState.messages.hasErrors then
      let mut errs : Array String := #[]
      for msg in cmdState.messages.toList do
        if msg.severity == MessageSeverity.error then
          errs := errs.push (← msg.toString)
      errMsg := some (String.intercalate "\n" errs.toList)
      break

  match errMsg with
  | some e => return .error e
  | none =>
    for tree in cmdState.infoState.trees do
      if let some (ci, mctx, goals) := findFirstTacticGoal none tree then
        if let some rootGoal := goals.head? then
          let ciFinal : ContextInfo := { ci with env := envBeforeStmt }
          return .ok { ci := ciFinal, mctx := mctx, goals := goals, rootGoal := rootGoal }
    return .error "failed to capture initial proof goal from theorem statement"

/-- Run one tactic (or a multi-line tactic block) on all goals of a saved state,
    exactly as the next line of a `by` block would. -/
def stepTactic (st : SavedState) (tacStr : String) :
    IO (Except String (SavedState × String)) := do
  let trimmed := tacStr.trimAscii.toString
  if trimmed.isEmpty then
    return .error "empty tactic"
  if st.goals.isEmpty then
    return .error "no goals remaining"
  -- Parse as a single tactic; failing that, as the body of a `by` block, which also
  -- accepts multi-line blocks such as `induction n with | zero => .. | succ n ih => ..`.
  -- Returns the syntax together with the exact text it was parsed from: source positions
  -- (used e.g. by "Try this" suggestions) refer to that text, so the FileMap must match it.
  let wrapped := "by\n" ++ String.intercalate "\n" ((trimmed.splitOn "\n").map fun ln => "  " ++ ln)
  let stxRes : Except String (Syntax × String) :=
    match Parser.runParserCategory st.ci.env `tactic trimmed "<tactic>" with
    | .ok s => .ok (s, trimmed)
    | .error e1 =>
      match Parser.runParserCategory st.ci.env `term wrapped "<tactic>" with
      | .ok byStx => .ok (byStx[1], wrapped)
      | .error _ => .error s!"parse error: {e1}"
  let (stx, parsedSrc) ← match stxRes with
    | .ok r => pure r
    | .error e => return .error e

  let coreCtx : Core.Context := {
    fileName := "<tactic>"
    fileMap := FileMap.ofString parsedSrc
    options := st.ci.options.setBool `Elab.async false
    maxHeartbeats := 200000000  -- Lean's default of 200000 (the option counts thousands)
    currNamespace := st.ci.currNamespace
    openDecls := st.ci.openDecls
  }
  let coreState : Core.State := { env := st.ci.env, ngen := st.ci.ngen }
  let metaState : Meta.State := { mctx := st.mctx }
  let termCtx : Term.Context := { declName? := st.ci.parentDecl?, errToSorry := false }

  let runAction : TermElabM (List MVarId × Option String) := do
    let remaining ← Tactic.run st.goals.head! do
      Tactic.setGoals st.goals
      Tactic.evalTactic stx
    let rootExpr ← instantiateMVars (mkMVar st.rootGoal)
    -- Reject tactics that closed a goal with `sorry` (e.g. via `sorry` or `admit`).
    if rootExpr.hasSorry then
      return (remaining, some "tactic introduced sorry")
    -- While a theorem is elaborated, its own name is a hidden local hypothesis (an
    -- "auxiliary declaration", there so that recursive definitions can call themselves).
    -- A proof that uses it is circular; the compiler would reject it only at the very end.
    let lctx := (← st.rootGoal.getDecl).lctx
    if lctx.any fun d => d.isAuxDecl && rootExpr.containsFVar d.fvarId then
      return (remaining, some "proof uses the theorem itself")
    return (remaining, none)

  try
    let ((((remaining, rejection), _), metaAfter), coreAfter) ←
      ((runAction.run termCtx {}).run {} metaState).toIO coreCtx coreState
    if coreAfter.messages.hasErrors then
      let mut errs : Array String := #[]
      for msg in coreAfter.messages.toList do
        if msg.severity == MessageSeverity.error then
          errs := errs.push (← msg.toString)
      return .error (String.intercalate "\n" errs.toList)
    if let some reason := rejection then
      return .error reason
    let ciNext : ContextInfo := { st.ci with env := coreAfter.env, ngen := coreAfter.ngen }
    let nextState : SavedState :=
      { ci := ciNext, mctx := metaAfter.mctx, goals := remaining, rootGoal := st.rootGoal }
    return .ok (nextState, ← ppGoals ciNext metaAfter.mctx remaining)
  catch e =>
    return .error (toString e)

def stateJson (sid : Nat) (st : SavedState) (pp : String) : Json :=
  Json.mkObj [
    ("ok", Json.bool true),
    ("sid", Json.num sid),
    ("state", Json.str pp),
    ("done", Json.bool st.goals.isEmpty)
  ]

def errorJson (msg : String) : Json :=
  Json.mkObj [("ok", Json.bool false), ("error", Json.str msg)]

def runRepl (baseEnv : Environment) : IO Unit := do
  let stdin ← IO.getStdin
  let stdout ← IO.getStdout
  let mut table : Array SavedState := #[]

  stdout.putStrLn (Json.mkObj [("ready", Json.bool true)]).compress
  stdout.flush

  repeat
    let line ← stdin.getLine
    if line.isEmpty then
      break  -- stdin closed
    let trimmed := line.trimAscii.toString
    if trimmed.isEmpty then
      continue
    let resp : Json ← match Json.parse trimmed with
      | .error err => pure (errorJson s!"json parse error: {err}")
      | .ok j =>
        let cmd := (j.getObjValAs? String "cmd").toOption.getD ""
        if cmd == "quit" then
          break
        else if cmd == "reset" then
          table := #[]
          pure <| Json.mkObj [("ok", Json.bool true)]
        else if cmd == "start" then
          let preamble := (j.getObjValAs? String "preamble").toOption.getD ""
          let stmt := (j.getObjValAs? String "stmt").toOption.getD ""
          match ← startTheorem baseEnv preamble stmt with
          | .error err => pure (errorJson err)
          | .ok st =>
            table := table.push st
            pure (stateJson (table.size - 1) st (← ppGoals st.ci st.mctx st.goals))
        else if cmd == "step" then
          let sid := (j.getObjValAs? Nat "sid").toOption.getD 999999999
          let tac := (j.getObjValAs? String "tactic").toOption.getD ""
          if h : sid < table.size then
            match ← stepTactic table[sid] tac with
            | .error err => pure (errorJson err)
            | .ok (nextSt, pp) =>
              table := table.push nextSt
              pure (stateJson (table.size - 1) nextSt pp)
          else
            pure (errorJson s!"invalid sid {sid}")
        else
          pure (errorJson s!"unknown cmd: {cmd}")
    stdout.putStrLn resp.compress
    stdout.flush

end LeanRepl

unsafe def main (args : List String) : IO Unit := do
  initSearchPath (← findSysroot)
  enableInitializersExecution
  let mods : Array Import :=
    if args.isEmpty then #[{ module := `Mathlib.Tactic }]
    else args.toArray.map fun m => { module := m.toName }
  let baseEnv ← importModules mods {} (loadExts := true)
  LeanRepl.runRepl baseEnv
