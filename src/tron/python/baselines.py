import argparse
import csv
import glob
import json
import math
import os
import random
import socket
import statistics
import struct
import sys
import time
from datetime import datetime

NOTHING, LEFT, RIGHT = 0, 1, 2
ACTION_NAMES = {NOTHING: "straight", LEFT: "left", RIGHT: "right"}
ANGLES_DEG = (
    -180, -165, -150, -135, -120, -105,
    -90, -75, -60, -45, -30, -15,
    0, 15, 30, 45, 60, 75,
    90, 105, 120, 135, 150, 165,
) 
POSITIVE_IS_RIGHT = True 

def heading_after(action, positive_is_right):
    """Heading (degrees relative to the current heading) after taking `action`.
    Armagetron turns are instant 90-degree events."""
    if action == NOTHING:
        return 0.0
    right = 90.0 if positive_is_right else -90.0
    return right if action == RIGHT else -right


class Agent:
    name = "agent"

    def reset(self):
        """Called at the start of every episode."""

    def get_action(self, obs) -> int:
        raise NotImplementedError

class RandomAgent(Agent):
    def __init__(self, p_turn=2 / 3, seed=None, name="random"):
        self.p_turn = p_turn
        self.rng = random.Random(seed)
        self.name = name

    def get_action(self, obs):
        if self.rng.random() < self.p_turn:
            return self.rng.choice((LEFT, RIGHT))
        return NOTHING

class HeuristicAgent(Agent):
    name = "heuristic"

    def __init__(self, angles=ANGLES_DEG, positive_is_right=POSITIVE_IS_RIGHT,
                 front_half_width=35.0, front_threshold=0.35, cooldown=3):
        self.angles = list(angles)
        self.positive_is_right = positive_is_right
        self.front_threshold = front_threshold
        self.cooldown = cooldown
        a = self.angles
        self.front = [i for i, x in enumerate(a) if abs(x) <= front_half_width] \
            or [min(range(len(a)), key=lambda i: abs(a[i]))]
        self.pos = [i for i, x in enumerate(a) if x > front_half_width]
        self.neg = [i for i, x in enumerate(a) if x < -front_half_width]
        self.wait = 0

    def reset(self):
        self.wait = 0

    def get_action(self, obs):
        s = obs["sensors"]
        if len(s) != len(self.angles):
            raise ValueError(f"got {len(s)} sensors but ANGLES_DEG has {len(self.angles)}")
        if self.wait > 0:
            self.wait -= 1
            return NOTHING
        if min(s[i] for i in self.front) >= self.front_threshold:
            return NOTHING
        pos = sum(s[i] for i in self.pos) / len(self.pos) if self.pos else 0.0
        neg = sum(s[i] for i in self.neg) / len(self.neg) if self.neg else 0.0
        self.wait = self.cooldown
        turn_positive = pos >= neg
        return RIGHT if turn_positive == self.positive_is_right else LEFT

class OneStepLookaheadAgent(Agent):
    name = "lookahead"

    def __init__(self, angles=ANGLES_DEG, positive_is_right=POSITIVE_IS_RIGHT,
                 cone_deg=35.0, safe_dist=0.5, turn_penalty=0.02):
        self.angles = list(angles)
        self.positive_is_right = positive_is_right
        self.cone_deg = cone_deg
        self.safe_dist = safe_dist
        self.turn_penalty = turn_penalty

    def clearance(self, s, theta):
        idx = [i for i, a in enumerate(self.angles) if abs(a - theta) <= self.cone_deg]
        if not idx:
            idx = [min(range(len(self.angles)), key=lambda i: abs(self.angles[i] - theta))]
        return min(s[i] for i in idx)

    def get_action(self, obs):
        s = obs["sensors"]
        if len(s) != len(self.angles):
            raise ValueError(f"got {len(s)} sensors but ANGLES_DEG has {len(self.angles)}")
        options = []
        for act in (NOTHING, LEFT, RIGHT):
            c = self.clearance(s, heading_after(act, self.positive_is_right))
            score = min(c, self.safe_dist) - (0.0 if act == NOTHING else self.turn_penalty)
            options.append((round(score, 6), c, act == NOTHING, act))
        return max(options)[3]   

def make_agent(name, args):
    kw = dict(angles=ANGLES_DEG, positive_is_right=not args.positive_is_left)
    if name == "random":
        return RandomAgent(2 / 3, args.seed, "random")
    if name == "random-lite":
        return RandomAgent(args.p_turn, args.seed, "random-lite")
    if name == "heuristic":
        return HeuristicAgent(front_threshold=args.front_threshold, cooldown=args.cooldown, **kw)
    if name == "lookahead":
        return OneStepLookaheadAgent(cone_deg=args.cone, safe_dist=args.safe_dist, **kw)
    raise SystemExit(f"unknown agent {name!r}; choose from {AGENT_NAMES}")


AGENT_NAMES = ["random", "random-lite", "heuristic", "lookahead"]

def stats(values):
    n = len(values)
    mean = statistics.fmean(values)
    sd = statistics.stdev(values) if n > 1 else 0.0
    return dict(n=n, mean=mean, sd=sd, ci=1.96 * sd / math.sqrt(n) if n > 1 else 0.0,
                median=statistics.median(values), lo=min(values), hi=max(values))


def stats_line(label, values):
    if not values:
        return f"{label}: no episodes yet"
    s = stats(values)
    return (f"{label}: n={s['n']}  mean={s['mean']:.1f} +/- {s['ci']:.1f} (95% CI)  "
            f"median={s['median']:.0f}  min={s['lo']:.0f}  max={s['hi']:.0f}")


def run_sim(args):
    """Run baselines in a small toy arena for a fast sanity check."""
    names = args.agents or AGENT_NAMES
    for name in names:
        if name not in AGENT_NAMES:
            raise SystemExit(f"unknown agent {name!r}; choose from {AGENT_NAMES}")

        agent = make_agent(name, args)
        frames_by_episode = []

        for _ in range(args.episodes):
            agent.reset()
            width, height = 32.0, 32.0
            x, y = width / 2.0, height / 2.0
            heading = 0.0
            trail = set()

            for frame in range(args.max_frames):
                sensors = []
                for angle in ANGLES_DEG:
                    theta = math.radians(heading + angle)
                    dx = math.cos(theta)
                    dy = math.sin(theta)
                    clearance = 1.0
                    for step in range(1, 26):
                        sample_x = x + dx * step
                        sample_y = y + dy * step
                        cell = (int(sample_x), int(sample_y))
                        if not (0 < sample_x < width - 1 and
                                0 < sample_y < height - 1) or cell in trail:
                            clearance = step / 25.0
                            break
                    sensors.append(clearance)

                observation = {
                    "sensors": sensors,
                    "available_actions": [True, True, True],
                }
                action = agent.get_action(observation)
                if action not in (NOTHING, LEFT, RIGHT):
                    action = NOTHING

                if action == LEFT:
                    heading -= 90.0
                elif action == RIGHT:
                    heading += 90.0

                heading %= 360.0
                trail.add((int(x), int(y)))
                theta = math.radians(heading)
                x += math.cos(theta)
                y += math.sin(theta)

                cell = (int(x), int(y))
                if not (0 < x < width - 1 and 0 < y < height - 1) or cell in trail:
                    frames_by_episode.append(frame + 1)
                    break
            else:
                frames_by_episode.append(args.max_frames)

        print(stats_line(f"[sim] {agent.name}", frames_by_episode), flush=True)


MAX_IPC_MESSAGE_BYTES = 1024 * 1024


def recv_exact(sock, length):
    data = bytearray()
    while len(data) < length:
        chunk = sock.recv(length - len(data))
        if not chunk:
            raise ConnectionError("Connection closed during message")
        data.extend(chunk)
    return bytes(data)


def receive_message(sock):
    header = recv_exact(sock, 4)
    message_length = struct.unpack("!I", header)[0]
    if not 0 < message_length <= MAX_IPC_MESSAGE_BYTES:
        raise ValueError("Invalid message length")
    return recv_exact(sock, message_length).decode("utf-8")


def run_server(agent, args):
    os.makedirs(args.out, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(args.out, f"{agent.name}_{stamp}.csv")
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(["episode", "frames", "return", "seconds"])

    server = socket.socket()
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(("127.0.0.1", args.port))
    server.listen()
    print(f"[baseline] agent={agent.name} listening on 127.0.0.1:{args.port}, logging to {log_path}",
          flush=True)

    t0 = time.time()
    episode, ep_frames, ep_return = 0, 0, 0.0
    all_frames, n_actions, reported = [], 0, False

    def report():
        print(stats_line(f"[baseline] {agent.name}", all_frames), flush=True)

    try:
        while True:
            client, _ = server.accept()
            with client:
                try:
                    msg = receive_message(client)
                except (ConnectionError, ValueError) as exc:
                    print(f"[baseline] IPC receive error: {exc}", flush=True)
                    continue
                if not msg:
                    continue
                if msg == "hello":
                    client.sendall(b"HELLO RECEIVED")
                    continue
                if msg == "EXIT":
                    client.sendall(b"EXIT MESSAGE RECEIVED")
                    break
                try:
                    obj = json.loads(msg)
                    mode = obj["mode"]
                    if mode == "GET_ACTION":
                        action = agent.get_action(obj)
                        available = obj.get("available_actions", [True, True, True])
                        if action not in (NOTHING, LEFT, RIGHT) or not available[action]:
                            action = NOTHING
                        n_actions += 1
                        if args.verbose and n_actions % args.verbose_every == 0:
                            print(f"[{agent.name}] sensors={[round(x, 2) for x in obj['sensors']]} "
                                  f"-> {ACTION_NAMES[action]}", flush=True)
                        client.sendall(str(action).encode("utf-8"))
                    elif mode == "TRANSITION_REWARD":
                        ep_frames += 1
                        ep_return += float(obj["reward"])
                        client.sendall(b"0")
                    elif mode == "EPISODE_END":
                        if not obj.get("done"):
                            raise ValueError("EPISODE_END must have done=True")
                        ep_return += float(obj["reward"])
                        episode += 1
                        if args.episodes is None or episode <= args.episodes:
                            all_frames.append(ep_frames)
                            with open(log_path, "a", newline="") as f:
                                csv.writer(f).writerow([episode, ep_frames,
                                                        round(ep_return, 3),
                                                        round(time.time() - t0, 1)])
                            print(f"[{agent.name}] episode {episode} ended after "
                                  f"{ep_frames} frames (return {ep_return:.1f}; "
                                  f"outcome={obj.get('outcome', 'unknown')})", flush=True)
                        ep_frames, ep_return = 0, 0.0
                        agent.reset()
                        if args.episodes is not None and episode >= args.episodes and not reported:
                            reported = True
                            report()
                            print("[baseline] target reached; further episodes are not "
                                  "logged. Ctrl+C to stop (the game keeps running).",
                                  flush=True)
                        client.sendall(b"0")
                    else:
                        client.sendall(b"MESSAGE RECEIVED")
                except Exception as e:                   # never let one bad message kill the run
                    print(f"[baseline] error on message {msg[:200]!r}: {e!r}", flush=True)
    except KeyboardInterrupt:
        print()
    finally:
        server.close()
        report()
        print(f"[baseline] results in {log_path}", flush=True)

def run_summarise(args):
    paths = [p for pat in args.files for p in (glob.glob(pat) or [pat])]
    rows = []
    for p in paths:
        with open(p, newline="") as f:
            frames = [float(r["frames"]) for r in csv.DictReader(f) if r.get("frames")]
        if frames:
            rows.append((os.path.splitext(os.path.basename(p))[0], stats(frames)))
    if not rows:
        sys.exit("no episodes found")
    if args.markdown:
        print("| run | episodes | mean frames | 95% CI | median | min | max |")
        print("|---|---|---|---|---|---|---|")
        for label, s in rows:
            print(f"| {label} | {s['n']} | {s['mean']:.1f} | +/- {s['ci']:.1f} | "
                  f"{s['median']:.0f} | {s['lo']:.0f} | {s['hi']:.0f} |")
    else:
        for label, s in rows:
            print(f"{label:32s} n={s['n']:4d}  mean={s['mean']:8.1f} +/- {s['ci']:6.1f}  "
                  f"median={s['median']:6.0f}  min={s['lo']:5.0f}  max={s['hi']:6.0f}")

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--seed", type=int, default=0)
        sp.add_argument("--p-turn", type=float, default=0.04, help="random-lite: P(turn) per frame")
        sp.add_argument("--front-threshold", type=float, default=0.35, help="heuristic")
        sp.add_argument("--cooldown", type=int, default=3, help="heuristic: frames to wait after a turn")
        sp.add_argument("--safe-dist", type=float, default=0.5, help="lookahead: clearance cap")
        sp.add_argument("--cone", type=float, default=35.0, help="lookahead: cone half-width (deg)")
        sp.add_argument("--positive-is-left", action="store_true",
                        help="flip if positive ray angles are on the cycle's LEFT")

    s = sub.add_parser("serve", help="run a baseline agent as the game's Python server")
    s.add_argument("agent", choices=AGENT_NAMES)
    s.add_argument("--port", type=int, default=9999)
    s.add_argument("--episodes", type=int, default=None, help="log this many episodes, then report")
    s.add_argument("--out", default="baseline_results")
    s.add_argument("--verbose", action="store_true", help="print sensors and chosen action")
    s.add_argument("--verbose-every", type=int, default=30)
    common(s)

    m = sub.add_parser("sim", help="sanity-check the agents in a toy arena (no game needed)")
    m.add_argument("agents", nargs="*", help=f"any of {AGENT_NAMES}; default all")
    m.add_argument("--episodes", type=int, default=200)
    m.add_argument("--max-frames", type=int, default=3000)
    common(m)

    u = sub.add_parser("summarise", help="table of mean frames survived per run")
    u.add_argument("files", nargs="+")
    u.add_argument("--markdown", action="store_true")

    args = p.parse_args()
    if args.cmd == "serve":
        run_server(make_agent(args.agent, args), args)
    elif args.cmd == "sim":
        run_sim(args)
    else:
        run_summarise(args)


if __name__ == "__main__":
    main()
