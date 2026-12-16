package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"strings"

	"github.com/inSeas0n/ckks-slot-compiler/go-egraph/internal/ckksrules"
	"github.com/inSeas0n/ckks-slot-compiler/go-egraph/internal/dred"
)

func readInput(path string) ([]byte, error) {
	if path == "" || path == "-" {
		return io.ReadAll(os.Stdin)
	}
	return os.ReadFile(path)
}

func writeOutput(path string, data []byte) error {
	if path == "" || path == "-" {
		_, err := os.Stdout.Write(data)
		return err
	}
	return os.WriteFile(path, data, 0o600)
}

func parseCSV(s string) []string {
	if strings.TrimSpace(s) == "" {
		return nil
	}
	parts := strings.Split(s, ",")
	out := make([]string, 0, len(parts))
	for _, p := range parts {
		if t := strings.TrimSpace(p); t != "" {
			out = append(out, t)
		}
	}
	return out
}

func cmdSaturateOrExport(args []string) error {
	fs := flag.NewFlagSet("saturate", flag.ContinueOnError)
	inPath := fs.String("in", "-", "input circuit JSON file (or '-' for stdin)")
	outPath := fs.String("out", "-", "output e-graph JSON file (or '-' for stdout)")
	disable := fs.String("disable", "", "comma-separated rule groups to disable")
	if err := fs.Parse(args); err != nil {
		return err
	}
	raw, err := readInput(*inPath)
	if err != nil {
		return err
	}
	var circuit ckksrules.CircuitInput
	if err := json.Unmarshal(raw, &circuit); err != nil {
		return fmt.Errorf("parse circuit JSON: %w", err)
	}
	circuit.DisabledGroups = append(circuit.DisabledGroups, parseCSV(*disable)...)

	comp := ckksrules.NewCompiler(circuit.MaxTermDepth)
	if err := comp.LoadAndSaturate(circuit); err != nil {
		return err
	}
	exp := comp.ExportEGraph()
	enc, err := json.MarshalIndent(exp, "", "  ")
	if err != nil {
		return err
	}
	return writeOutput(*outPath, append(enc, '\n'))
}

func cmdRetractRule(args []string) error {
	fs := flag.NewFlagSet("retract-rule", flag.ContinueOnError)
	inPath := fs.String("in", "-", "input circuit JSON file (or '-' for stdin)")
	outPath := fs.String("out", "-", "output ablation report JSON file (or '-' for stdout)")
	group := fs.String("group", "", "rule group to retract decrementally via DRed-CC v2")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *group == "" {
		return fmt.Errorf("--group is required")
	}
	raw, err := readInput(*inPath)
	if err != nil {
		return err
	}
	var circuit ckksrules.CircuitInput
	if err := json.Unmarshal(raw, &circuit); err != nil {
		return fmt.Errorf("parse circuit JSON: %w", err)
	}
	report, err := ckksrules.BenchmarkDecrementalRetract(circuit, *group)
	if err != nil {
		return err
	}
	enc, err := json.MarshalIndent(report, "", "  ")
	if err != nil {
		return err
	}
	return writeOutput(*outPath, append(enc, '\n'))
}

func cmdEmitLean(args []string) error {
	fs := flag.NewFlagSet("emit-lean", flag.ContinueOnError)
	inPath := fs.String("in", "-", "input circuit JSON file (or '-' for stdin)")
	outPath := fs.String("out", "-", "output Lean 4.37.0 certificate file (or '-' for stdout)")
	lhsName := fs.String("lhs", "", "LHS named node")
	rhsName := fs.String("rhs", "", "RHS named node (optional if --rhs-op is set)")
	rhsOp := fs.String("rhs-op", "", "find equivalent RHS node by operator name in LHS's e-class")
	retract := fs.String("retract", "", "optional comma-separated rule groups to retract before proof extraction")
	ns := fs.String("namespace", "SlotGraphCert", "Lean namespace")
	thm := fs.String("theorem", "circuit_equiv_cert", "Lean theorem name")
	verify := fs.Bool("verify", false, "verify emitted certificate directly with lean")
	if err := fs.Parse(args); err != nil {
		return err
	}
	if *lhsName == "" {
		return fmt.Errorf("--lhs is required")
	}
	raw, err := readInput(*inPath)
	if err != nil {
		return err
	}
	var circuit ckksrules.CircuitInput
	if err := json.Unmarshal(raw, &circuit); err != nil {
		return fmt.Errorf("parse circuit JSON: %w", err)
	}
	comp := ckksrules.NewCompiler(circuit.MaxTermDepth)
	if err := comp.LoadAndSaturate(circuit); err != nil {
		return err
	}
	retracted := parseCSV(*retract)
	for _, g := range retracted {
		if err := comp.RetractRuleGroup(g); err != nil {
			return err
		}
	}
	lhsID, ok := comp.RawIDOf(*lhsName)
	if !ok {
		return fmt.Errorf("unknown LHS node %q", *lhsName)
	}
	var rhsID dred.RawID
	if *rhsName != "" {
		var okR bool
		rhsID, okR = comp.RawIDOf(*rhsName)
		if !okR {
			return fmt.Errorf("unknown RHS node %q", *rhsName)
		}
	} else if *rhsOp != "" {
		info, okOp := ckksrules.LookupOpByName(*rhsOp)
		if !okOp {
			return fmt.Errorf("unknown operator %q", *rhsOp)
		}
		var okEq bool
		rhsID, okEq = comp.FindEquivalentByOp(lhsID, info.ID)
		if !okEq {
			return fmt.Errorf("no equivalent %s node in e-class of %q", *rhsOp, *lhsName)
		}
	} else {
		return fmt.Errorf("either --rhs or --rhs-op is required")
	}

	_, leanSrc, err := comp.EmitProofCertificate(lhsID, rhsID, dred.LeanEmitOptions{
		Namespace:       *ns,
		TheoremName:     *thm,
		RetractedAxioms: retracted,
	})
	if err != nil {
		return err
	}
	if *verify {
		res, verr := dred.VerifyLeanProof(leanSrc)
		if verr != nil {
			return fmt.Errorf("lean verification failed: %w\nstdout:\n%s\nstderr:\n%s", verr, res.Stdout, res.Stderr)
		}
	}
	return writeOutput(*outPath, []byte(leanSrc))
}

func cmdGenCertVerify(args []string) error {
	fs := flag.NewFlagSet("gen-cert-verify", flag.ContinueOnError)
	outPath := fs.String("out", "", "path to write lean/CertVerify.lean")
	verify := fs.Bool("verify", true, "verify generated CertVerify.lean with lean")
	if err := fs.Parse(args); err != nil {
		return err
	}

	// Build a canonical multi-layer SwiGLU + Galois/Phase + CrossProd + Post-Retraction circuit
	// and emit 3 distinct kernel-checked Lean 4.37.0 proof certificates into one standalone file.
	circuit := ckksrules.CircuitInput{
		Name:         "swiglu_t4_certificate_suite",
		MaxTermDepth: 8,
		Nodes: []ckksrules.CircuitNodeSpec{
			{Name: "x_real", Op: "InputReal", Packing: "REAL_ONLY"},
			{Name: "w_gate", Op: "Weight"},
			{Name: "w_up", Op: "Weight"},
			{Name: "c_bias", Op: "Const", Const: "bias_half"},
			{Name: "k_odd", Op: "RotStep", Const: "k1"},
			{Name: "g_out", Op: "MatVec", Args: []string{"w_gate", "x_real"}},
			{Name: "u_out", Op: "MatVec", Args: []string{"w_up", "x_real"}},
			{Name: "paired_gu", Op: "Pair", Args: []string{"g_out", "u_out"}},
			{Name: "shifted_gu", Op: "AddDualConst", Args: []string{"paired_gu", "c_bias"}},
			{Name: "conj_shifted", Op: "Conj", Args: []string{"shifted_gu"}},
			{Name: "sq_gu", Op: "LaneSq", Args: []string{"paired_gu"}},
			{Name: "xprod_gu", Op: "CrossProdA", Args: []string{"paired_gu"}},
			{Name: "m_gu", Op: "PhaseM", Args: []string{"paired_gu"}},
			{Name: "rot_odd_m_gu", Op: "RotOdd", Args: []string{"k_odd", "m_gu"}},
		},
		Roots: []string{"paired_gu", "conj_shifted", "sq_gu", "xprod_gu", "rot_odd_m_gu"},
	}

	comp := ckksrules.NewCompiler(circuit.MaxTermDepth)
	if err := comp.LoadAndSaturate(circuit); err != nil {
		return err
	}

	var sections []string
	sections = append(sections, "/-\n  CertVerify.lean — SlotGraph Pillar I, Theorem T4 (Auto-Emitted by go-egraph DRed-CC v2).\n  Pure Init-only Lean 4.37.0 per-circuit equivalence certificates.\n  Zero Mathlib, zero sorryAx, zero native_decide, zero grind, zero Classical.choice.\n-/\n")

	emitCase := func(lhsName, rhsOp, ns, thm string, retracted []string) error {
		lhsID, ok := comp.RawIDOf(lhsName)
		if !ok {
			return fmt.Errorf("missing %q", lhsName)
		}
		info, _ := ckksrules.LookupOpByName(rhsOp)
		rhsID, okEq := comp.FindEquivalentByOp(lhsID, info.ID)
		if !okEq {
			return fmt.Errorf("no %s equivalent for %q", rhsOp, lhsName)
		}
		_, src, err := comp.EmitProofCertificate(lhsID, rhsID, dred.LeanEmitOptions{
			Namespace:       ns,
			TheoremName:     thm,
			RetractedAxioms: retracted,
		})
		if err != nil {
			return err
		}
		sections = append(sections, src)
		return nil
	}

	// Certificate 1: Full SwiGLU Complex Linear Fusion + 3D TH-BSGS equivalence.
	if err := emitCase("paired_gu", "THBSGS3DComplex", "SlotGraph.CertVerify.SwiGLUFusion", "paired_matvec_eq_thbsgs3d_complex", nil); err != nil {
		return err
	}
	// Certificate 2: CrossProd Form A -> Form B conjugate-hoisting equivalence.
	if err := emitCase("xprod_gu", "CrossProdB", "SlotGraph.CertVerify.CrossProdHoist", "crossprod_formA_eq_formB_cert", nil); err != nil {
		return err
	}
	// Certificate 3: Conj(AddDualConst(z, c)) -> AddDualConstConj(Conj(z), c) [c*(1-i)].
	if err := emitCase("conj_shifted", "AddDualConstConj", "SlotGraph.CertVerify.DualConstConj", "conj_dual_const_hoist_cert", nil); err != nil {
		return err
	}
	// Certificate 4: Post-Retraction zero-ghost survival certificate!
	// Retract ComplexFusion + THBSGS3D decrementally, then certify surviving odd-rotation PhaseM sign flip.
	if err := comp.RetractRuleGroup(ckksrules.GroupComplexFusion); err != nil {
		return err
	}
	if err := comp.RetractRuleGroup(ckksrules.GroupTHBSGS3D); err != nil {
		return err
	}
	if err := emitCase("rot_odd_m_gu", "Neg", "SlotGraph.CertVerify.PostRetractPhase", "odd_rot_phaseM_post_retract_cert",
		[]string{ckksrules.GroupComplexFusion, ckksrules.GroupTHBSGS3D}); err != nil {
		return err
	}

	combined := strings.Join(sections, "\n")
	if *verify {
		res, verr := dred.VerifyLeanProof(combined)
		if verr != nil {
			return fmt.Errorf("CertVerify.lean failed lean verification: %w\nstdout:\n%s\nstderr:\n%s", verr, res.Stdout, res.Stderr)
		}
	}
	return writeOutput(*outPath, []byte(combined))
}

func main() {
	if len(os.Args) < 2 {
		fmt.Fprintln(os.Stderr, "usage: slotgraph-egraph <saturate|retract-rule|export-egraph|emit-lean|gen-cert-verify> [flags]")
		os.Exit(2)
	}
	var err error
	switch os.Args[1] {
	case "saturate", "export-egraph":
		err = cmdSaturateOrExport(os.Args[2:])
	case "retract-rule":
		err = cmdRetractRule(os.Args[2:])
	case "emit-lean":
		err = cmdEmitLean(os.Args[2:])
	case "gen-cert-verify":
		err = cmdGenCertVerify(os.Args[2:])
	default:
		err = fmt.Errorf("unknown subcommand %q", os.Args[1])
	}
	if err != nil {
		fmt.Fprintf(os.Stderr, "slotgraph-egraph error: %v\n", err)
		os.Exit(1)
	}
}
