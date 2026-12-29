"""Experiment configuration for GeoTrust-MPR simulations."""
from dataclasses import dataclass, asdict, replace

# Zhou et al. (2026) empirical LoS PLR model  P(d) = 1 / (exp(a d + b) + c)
PLR_A, PLR_B, PLR_C = -1.61, 9.97, 1.01

ATTACK_TYPES = ("A1", "A2", "A9", "A10a", "A10b")


@dataclass(frozen=True)
class Config:
    n: int = 50                 # swarm size
    rc: float = 4.0             # communication range [m]
    mean_degree: float = 12.0   # target mean one-hop degree (sets cube side)
    speed: float = 1.0          # max speed v_max [m/s]
    T: float = 0.1              # ranging period [s]
    sigma: float = 0.03         # ranging noise shared by both ends of a DS-TWR exchange [m]
    sigma_ind: float = 0.01     # independent per-end timestamp noise [m]
    att_frac: float = 0.10      # fraction of insider attackers
    attack: str = "all"         # none | A1 | A2 | A9 | A10a | A10b | PHY | all
    f: int = 1                  # robustness parameter of the relay cover
    gamma: float = 1.2
    qmin: str = "single"        # "single": best single-relay Q_min (primary) | "all": product over all relays (RangeGuard port of Alg. 1)
    beta: float = 0.7           # fusion weight of P(d) vs EWMA
    alpha: float = 0.3          # EWMA factor
    rounds: int = 40
    warmup: int = 10
    eval_every: int = 5
    flat: bool = False          # fixed-altitude (near-coplanar) formation
    floods: int = 10            # MPR-flooding trials per evaluation round
    ilp: bool = True            # run exact ILP oracles
    q_drop: float = 1.0         # attacker drop probability on forwarded traffic (1 = black-hole)
    n_obst: int = 0             # number of box obstacles (NLoS scenario)
    strong_frac: float = 0.7    # one-sided claims shorter than strong_frac*rc blame the claimant
    wd_msgs: int = 25           # data broadcasts per verifier per watchdog window (20 ms period)
    wd_z: float = 3.5           # watchdog conviction threshold (one-sided z)
    wd_win: float = 0.0         # watchdog evidence memory [s]: counts fade by exp(-dt/wd_win) per window (0 = cumulative, v1.x)
    wd_hold: float = 0.0        # watchdog flag lifetime [s] after the last failing test (0 = permanent, v1.x)
    wd_k: int = 1               # watchdog: consecutive failing window tests needed to set a flag (1 = v1.x)
    wd_robust: bool = False     # watchdog expectation: Jensen-corrected (1-e)^2 and its estimation error as a systematic
                                # variance term (False = v1.x test)
    tau_scale: float = 1.0      # sensitivity study: multiplies every calibrated verification threshold
    att_place: str = "random"   # insider placement: random | degree | betweenness (targeted, on the initial graph)
    blame: str = "threshold"    # reciprocity blame: "threshold" (order-independent, degree >= coll_f+1) | "greedy" (v1.0 cover)
    coll_f: int = 2             # collusion bound: insiders assumed to lie to any one honest neighbour (threshold rule)
    one_sided: str = "claimant" # one-sided link claims: "claimant" (v1.0: blame the claimant) | "edge" (count as a
                                # disagreement edge only; cannot be abused by omission or caused by a lost report) |
                                # "geometry" (edge, plus claimant blame if the claim violates the triangle inequality
                                # w.r.t. the verifier's own distances to both ends)
    geo_k: float = 4.0          # margin of the geometry rule in units of sqrt(3)*sigma_total
    obs: str = "ideal"          # observation model: "ideal" (v1.0: all claims complete and current at every verifier)
                                # | "ru" (RU loss, two-way-ranging freshness, verifier views, labels; see geotrust/obs.py)
    ru_loss: float = 0.0        # extra RU loss rate on top of the distance-dependent channel loss (obs="ru")
    ru_burst: float = 1.0       # mean burst length of RU losses (1 = independent)
    claim_ttl: int = 2          # periods a measured distance stays in an agent's table without a new exchange
    fresh_w: int = 2            # periods a received RU stays usable at a verifier (after the TESLA period)
    persist: int = 6            # consecutive periods a one-sided claim must persist to become evidence (2*(claim_ttl+1))
    frame_k: int = 3            # A15 coordinated framing: insiders per group lying to one shared honest victim
    # ---- Drones extension (defaults reproduce v1.1.0)
    mobility: str = "rwp"       # "rwp": 3D random waypoint | "rpgm": 3D reference-point group mobility (formations)
    groups: int = 5             # rpgm: number of formations
    group_r: float = 0.75       # rpgm: formation radius in units of rc
    traffic: str = "pairs"      # "pairs": random honest pairs | "gcs": telemetry to / commands from a gateway drone
    onset: int = 0              # round at which insiders start to attack (honest before; 0 = from the start)
    badmouth: bool = True       # trust baselines: insiders bad-mouth honest neighbours and ballot-stuff each other
    trust_th: float = 0.5       # trust baselines: conviction threshold on the expected reputation
    trust_dev: float = 0.3      # trust baselines: deviation test for second-hand ratings (CONFIDANT-style)
    trust_q: int = 2            # robust trust baseline: minimum number of raters with evidence
    trust_nmin: float = 10.0    # trust baselines: faded observations needed before a rating counts as evidence
    bm_scale: float = 1.0       # trust baselines: strength of bad-mouthing / ballot-stuffing (1 = full faded history)
    seed: int = 0
    device: str = "cuda:0"

    def key(self):
        """Signature used for the attack-free calibration of verification thresholds."""
        return (f"n{self.n}_rc{self.rc}_v{self.speed}_s{self.sigma}_d{self.mean_degree}_flat{int(self.flat)}"
                + (f"_si{self.sigma_ind}" if self.sigma_ind != 0.01 else "")
                + (f"_obst{self.n_obst}" if self.n_obst else "")
                + (f"_rpgm{self.groups}r{self.group_r}" if self.mobility == "rpgm" else "")
                + (f"_ru{self.ru_loss}_b{self.ru_burst}_t{self.claim_ttl}_w{self.fresh_w}" if self.obs == "ru" else ""))

    def asdict(self):
        return asdict(self)

    def with_(self, **kw):
        return replace(self, **kw)
