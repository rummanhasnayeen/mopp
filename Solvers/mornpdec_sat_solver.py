import threading
from typing import Dict, List, Optional, Tuple

# from pysat.card import CardEnc
from pysat.formula import CNF, IDPool
from pysat.solvers import Minisat22

from Models.mornp_instance import MORNPInstance


class MORNPDECSATSolver:
    def __init__(self, instance: MORNPInstance):
        self.instance = instance
        self.instance.validate()

        self.cnf = CNF()
        self.vpool = IDPool()

        self.objectives = instance.objectives
        self.positive_plans = instance.positive_plans
        self.negative_plans = instance.negative_plans
        self.sample_plans = instance.all_sample_plans
        self.k = instance.k

        # variable ids
        self.x_vars: Dict[str, int] = {}  # x_i
        self.t_vars: Dict[Tuple[int, int], int] = {}  # t_(i,j) for cardinality encoding

        self._init_x_vars()

    def _x(self, obj: str) -> int:
        return self.x_vars[obj]

    def _t(self, i: int, j: int) -> int:
        key = (i, j)
        if key not in self.t_vars:
            self.t_vars[key] = self.vpool.id(f"t::{i}::{j}")
        return self.t_vars[key]

    def _init_x_vars(self) -> None:
        for obj in self.objectives:
            self.x_vars[obj] = self.vpool.id(f"x::{obj}")

    def g_value(self, pi: str, pi_prime: str, obj: str) -> int:
        # g_(pi,pi',obj) = 1 iff value(pi,obj) > value(pi_prime,obj)
        v_pi = self.instance.plan_values[pi][obj]
        v_pi_prime = self.instance.plan_values[pi_prime][obj]
        return 1 if v_pi > v_pi_prime else 0

    def _better_set(self, plan_a: str, plan_b: str) -> List[str]:
        # G_{a,b} = { obj : V^a_obj > V^b_obj }, i.e. objectives on which
        # plan_a is strictly better than plan_b.
        values = self.instance.plan_values
        return [
            obj for obj in self.objectives
            if values[plan_a][obj] > values[plan_b][obj]
        ]

    def build_formula(self) -> None:
        #  Phi_S AND Phi_<=k
        self._add_pairwise_mornp_constraints()
        self._add_cardinality_constraint()

    def _add_pairwise_mornp_constraints(self) -> None:
        # Case (a): pi in P+, pi' in P-.
        #   Phi(pi,pi') = OR_{i in G_{pi,pi'}} x_i
        # A single clause per pair -- no auxiliary variables. This enforces
        # BOTH that pi' does not dominate pi AND that pi' is not indifferent
        # to pi: if some selected objective strictly favors pi, pi' can
        # neither match pi everywhere (indifference) nor be >= everywhere
        # with a strict edge somewhere (domination). An empty G_{pi,pi'}
        # means pi is never strictly better than pi' anywhere -- no Omega
        # can satisfy this pair, so we add an empty (UNSAT-forcing) clause.
        for pi in self.positive_plans:
            for pi_prime in self.negative_plans:
                better = self._better_set(pi, pi_prime)
                if not better:
                    self.cnf.append([])  # UNSAT
                else:
                    self.cnf.append([self._x(obj) for obj in better])

        # Case (b): pi, pi'' both in P+, pi != pi'' (every ordered pair).
        #   Phi(pi,pi'') = AND_{j in G_{pi'',pi}} ( NOT x_j OR OR_{i in G_{pi,pi''}} x_i )
        # Enforces only that pi'' does not dominate pi -- ties between two
        # positive plans are allowed, unlike case (a). If G_{pi'',pi} is
        # empty, pi'' never strictly beats pi anywhere, so it trivially
        # cannot dominate pi and no clauses are needed for this pair.
        for pi in self.positive_plans:
            for pi_double_prime in self.positive_plans:
                if pi == pi_double_prime:
                    continue
                pi_wins = self._better_set(pi, pi_double_prime)        # G_{pi,pi''}
                pi2_wins = self._better_set(pi_double_prime, pi)       # G_{pi'',pi}
                pi_wins_literals = [self._x(obj) for obj in pi_wins]
                for obj_j in pi2_wins:
                    self.cnf.append([-self._x(obj_j)] + pi_wins_literals)

    def _add_cardinality_constraint(self) -> None:
        # t_(i,j)
        n = len(self.objectives)
        k = self.k

        # k >= n
        if k >= n:
            return

        def x_at(i: int) -> int:
            obj = self.objectives[i - 1]
            return self._x(obj)

        #   (!x_i ∨ t_{i,1})
        for i in range(1, n + 1):
            self.cnf.append([-x_at(i), self._t(i, 1)])

        #   (!t_{i-1,j} ∨ t_{i,j})
        for i in range(2, n + 1):
            for j in range(1, k + 1):
                self.cnf.append([-self._t(i - 1, j), self._t(i, j)])

        #   (!x_i ∨ !t_{i-1,j-1} ∨ t_{i,j})
        for i in range(2, n + 1):
            for j in range(2, k + 1):
                self.cnf.append([-x_at(i), -self._t(i - 1, j - 1), self._t(i, j)])

        #   (!x_i ∨ !t_{i-1,k})
        for i in range(2, n + 1):
            self.cnf.append([-x_at(i), -self._t(i - 1, k)])

    def solve(self, time_limit_sec: Optional[float] = None) -> Dict:
        """
        `time_limit_sec=None` (default) preserves the original, unbounded
        behavior exactly -- existing callers that don't pass this argument
        see no change. When given, mirrors MOPPDECSATSolver.solve()'s
        timeout pattern: a background timer interrupts the solver and the
        call returns with "timed_out": True instead of hanging indefinitely.
        """
        with Minisat22(bootstrap_with=self.cnf.clauses) as solver:  # Minisat because its lightweight(gemini)
            timed_out = False
            timer = None

            if time_limit_sec is not None:
                def _timeout():
                    nonlocal timed_out
                    timed_out = True
                    try:
                        solver.interrupt()
                    except Exception:
                        pass

                timer = threading.Timer(time_limit_sec, _timeout)
                timer.daemon = True
                timer.start()

            try:
                sat = solver.solve()
            finally:
                if timer is not None:
                    timer.cancel()

            if timed_out:
                return {
                    "sat": None,
                    "selected_objectives": [],
                    "model": None,
                    "timed_out": True,
                }

            if not sat:
                return {
                    "sat": False,
                    "selected_objectives": [],
                    "model": None,
                    "timed_out": False,
                }

            model = solver.get_model()
            model_set = set(model)

            selected = [
                obj for obj in self.objectives
                if self._x(obj) in model_set
            ]

            # DEBUG PRINT
            self.print_cardinality_debug(model)

            return {
                "sat": True,
                "selected_objectives": selected,
                "model": model,
                "timed_out": False,
            }

    def explain_pair_constants(self, pi: str, pi_prime: str) -> Dict[str, int]:
        # return g_(pi,pi',i)

        return {
            obj: self.g_value(pi, pi_prime, obj)
            for obj in self.objectives
        }

    # Debug prints below are O(|P+|*|P+ U P-|*|O|) and O(|O|*k) respectively
    # -- fine for small case-study instances, but at stress-test scale
    # (hundreds of objectives/plans) they can emit tens of millions of
    # lines from a single call, dwarfing the actual (now-cheap) SAT solve
    # time. Skip automatically past this line-count threshold rather than
    # silently hanging on print volume; still available for anyone who
    # calls them directly with force=True on a large instance.
    DEBUG_PRINT_LINE_THRESHOLD = 2_000

    def print_pairwise_debug(self, force: bool = False) -> None:
        estimated_lines = len(self.positive_plans) * len(self.sample_plans) * len(self.objectives)
        if not force and estimated_lines > self.DEBUG_PRINT_LINE_THRESHOLD:
            print(f"=== MORNP Pairwise g(pi, pi', i) constants: skipped "
                  f"(|P+|*|P+ U P-|*|O| = {estimated_lines} exceeds "
                  f"{self.DEBUG_PRINT_LINE_THRESHOLD}; pass force=True to print anyway) ===")
            return

        print("=== MORNP Pairwise g(pi, pi', i) constants ===")
        for pi in self.positive_plans:
            for pi_prime in self.sample_plans:
                g_map = self.explain_pair_constants(pi, pi_prime)
                print(f"\nPair (pi={pi}, pi'={pi_prime})")
                for obj in self.objectives:
                    print(f"  g[{pi},{pi_prime},{obj}] = {g_map[obj]}")

    def print_cardinality_debug(self, model: List[int], force: bool = False) -> None:
        # t_(i,j) vars
        n = len(self.objectives)
        k = self.k

        estimated_lines = n * k
        if not force and estimated_lines > self.DEBUG_PRINT_LINE_THRESHOLD:
            print(f"\n=== Cardinality t(i,j) variable values: skipped "
                  f"(|O|*k = {estimated_lines} exceeds "
                  f"{self.DEBUG_PRINT_LINE_THRESHOLD}; pass force=True to print anyway) ===")
            return

        print("\n=== Cardinality t(i,j) variable values ===")

        model_set = set(model)

        if k >= n:
            print("Cardinality constraint inactive (k >= n)")
            return

        for i in range(1, n + 1):
            row = []
            for j in range(1, k + 1):
                t_var = self._t(i, j)
                val = 1 if t_var in model_set else 0
                row.append(f"t({i},{j})={val}")
            print("  " + ", ".join(row))

    def _dominates_under_objectives(
        self,
        plan_a: str,
        plan_b: str,
        selected_objectives: List[str],
    ) -> bool:
        """
        Return True iff plan_a Pareto-dominates plan_b
        under the selected objectives.
        """
        if not selected_objectives:
            return False

        values = self.instance.plan_values

        all_ge = all(
            values[plan_a][obj] >= values[plan_b][obj]
            for obj in selected_objectives
        )
        one_gt = any(
            values[plan_a][obj] > values[plan_b][obj]
            for obj in selected_objectives
        )
        return all_ge and one_gt

    def _indifferent_under_objectives(
        self,
        plan_a: str,
        plan_b: str,
        selected_objectives: List[str],
    ) -> bool:
        """
        Return True iff plan_a and plan_b have equal values on every
        selected objective (indifferent under the certificate).
        """
        if not selected_objectives:
            return True

        values = self.instance.plan_values
        return all(
            values[plan_a][obj] == values[plan_b][obj]
            for obj in selected_objectives
        )

    def verify_certificate(self, selected_objectives: List[str]) -> Dict:
        """
        Verify the MORNP-DEC certificate Ω in polynomial time.

        Checks:
          1. |Ω| <= k
          2. For every pi in P+ and pi' in P-, pi' neither dominates nor is
             indifferent to pi under Ω.
          3. For every distinct pi, pi'' in P+, pi'' does not dominate pi
             under Ω (indifference between two P+ plans is allowed).
        """
        unknown = [obj for obj in selected_objectives if obj not in self.objectives]
        if unknown:
            return {
                "verified": False,
                "cardinality_ok": False,
                "nondominance_ok": False,
                "reason": f"Unknown objectives in certificate: {unknown}",
                "violations": [],
                "time_complexity": "O(1) early reject",
            }

        if len(selected_objectives) > self.k:
            return {
                "verified": False,
                "cardinality_ok": False,
                "nondominance_ok": False,
                "reason": f"Certificate size {len(selected_objectives)} exceeds k={self.k}",
                "violations": [],
                "time_complexity": "O(1)",
            }

        violations = []

        # P- vs P+: pi' must neither dominate nor be indifferent to pi.
        for pi in self.positive_plans:
            for pi_prime in self.negative_plans:
                if self._dominates_under_objectives(pi_prime, pi, selected_objectives):
                    violations.append({
                        "positive_plan": pi,
                        "violating_plan": pi_prime,
                        "type": "dominated_by_negative",
                    })
                elif self._indifferent_under_objectives(pi_prime, pi, selected_objectives):
                    violations.append({
                        "positive_plan": pi,
                        "violating_plan": pi_prime,
                        "type": "indifferent_to_negative",
                    })

        # P+ vs P+: pi'' must not dominate pi (indifference is allowed).
        for pi in self.positive_plans:
            for pi_double_prime in self.positive_plans:
                if pi == pi_double_prime:
                    continue
                if self._dominates_under_objectives(pi_double_prime, pi, selected_objectives):
                    violations.append({
                        "positive_plan": pi,
                        "violating_plan": pi_double_prime,
                        "type": "dominated_by_positive",
                    })

        nondominance_ok = len(violations) == 0

        return {
            "verified": nondominance_ok,
            "cardinality_ok": True,
            "nondominance_ok": nondominance_ok,
            "reason": None if nondominance_ok else "Some positive plan is dominated by, or indifferent to, a disallowed plan under the returned certificate.",
            "violations": violations,
            "time_complexity": "O(|P+| * |P+ U P-| * |O|)",
        }

    def solve_and_verify(self) -> Dict:
        """
        Solve first, then verify the returned certificate.
        Returns everything solve() returns, plus 'verification'.
        """
        result = self.solve()

        if not result["sat"]:
            result["verification"] = None
            return result

        result["verification"] = self.verify_certificate(
            result["selected_objectives"]
        )
        return result
