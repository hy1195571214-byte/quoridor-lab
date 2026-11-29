const modes = {
  direct: "直接选招",
  global: "全局 MCTS",
  guarded: "新版下墙 MCTS",
  "az-repetition": "AlphaZero · 防重复搜索",
  "guarded-route": "墙位复核 MCTS",
  "global-route": "全局 MCTS · 墙位复核",
};
const benchmarks = {
  bfs: "BFS 最短路",
  random: "随机基线",
  level1: "搜索型 AI · 简单",
  level2: "搜索型 AI · 中等",
  level3: "搜索型 AI · 困难",
};

export function arenaStandings(course) {
  const selected = course?.selected_full_arena;
  const full = course?.wall_full_arena;
  const earlier = course?.phase2?.full64;
  const historicalProgress = full?.status === "running" ? full : null;
  const progress = selected?.status === "running" ? selected : historicalProgress;
  if (selected?.status === "completed" && selected.ratings?.length) return { ...selected, progress };
  if (full?.ratings?.length) {
    return { ...full, pairs: historicalProgress?.published_pairs ?? full.pairs, round: "最新完整 Arena", progress };
  }
  if (earlier?.ratings?.length) return { ...earlier, round: "第二阶段 Arena", progress };
  if (course?.final?.ratings?.length) return { ...course.final, round: "第一阶段 Arena", progress };
  return { ratings: [], progress };
}

export function arenaIsRunning(course) {
  return course?.selected_full_arena?.status === "running"
    || course?.wall_full_arena?.status === "running"
    || ["running", "retrying"].includes(course?.phase3_loop?.status)
    || ["selfplay", "training", "evaluating"].includes(course?.phase3?.status);
}

export function fixedOpponentRows(course, t) {
  const benchmark = course?.az_benchmark;
  const models = benchmark?.history?.[0]?.models;
  const full = course?.wall_full_arena;
  // Older servers expose the frozen reference through the published round-35 standings.
  const reference = benchmark?.reference_ratings ?? (full?.status === "completed" && full.selfplay_round === 35
    ? Object.fromEntries(full.ratings ?? []) : {});
  const ids = Object.keys(models?.mlp?.opponents ?? reference);
  return ids.filter(id => /^(?:(?:mlp|cnn32)-level[1-5]|level[1-3])$/.test(id))
    .map(id => {
      const match = /^(mlp|cnn32)-level([1-5])$/.exec(id);
      return {
        id, name: match ? `${match[1] === "mlp" ? "MLP" : "CNN"} Level ${match[2]}` : t(benchmarks[id]),
        elo: reference[id], mlp: models?.mlp?.opponents[id], cnn32: models?.cnn32?.opponents[id],
      };
    }).sort((a, b) => (b.elo ?? -Infinity) - (a.elo ?? -Infinity) || a.id.localeCompare(b.id));
}

function roundModelName(architecture, round, t) {
  return t("{model} 第 {round} 轮", { model: architecture === "mlp" ? "MLP" : "CNN", round });
}

export function selfplayStandings(course, selectedRound, t) {
  const rounds = course?.selfplay_rounds ?? [];
  const round = rounds.find(item => item.round === selectedRound) ?? rounds[0];
  const entries = (round?.entries ?? []).map(row => ({
    ...row,
    id: `${round.round}-${row.architecture}-${row.mode}`,
    name: roundModelName(row.architecture, round.round, t),
    modeName: t(modes[row.mode] ?? row.mode),
  }));
  return { round, rounds, entries };
}

export function arenaEntries(standings, t) {
  const specialists = new Map((standings.models ?? []).map(row => [row.name, row]));
  return standings.ratings.map(([id, elo], index) => {
    const specialist = specialists.get(id);
    const [, architecture, variant] = /^(mlp|cnn32)-(.+)$/.exec(id) ?? [];
    const group = specialist?.arch ?? architecture ?? "baseline";
    const architectureName = group === "mlp" ? "MLP" : "CNN";
    let name = t(benchmarks[id] ?? id);
    let mode = "";
    if (specialist?.label) {
      name = Number.isSafeInteger(specialist.selfplay_round)
        ? t("第 {round} 轮 {model}", { round: specialist.selfplay_round, model: architectureName })
        : t(specialist.label);
      if (specialist.search_depth === 1) mode = t("一层搜索 · 单步启发式");
      else if (specialist.search_depth > 1) mode = t("{depth} 层搜索 · Minimax", { depth: specialist.search_depth });
      else if (specialist.simulations) {
        const strategy = t(specialist.mode === "global-256" ? modes.global : modes[specialist.mode]);
        mode = t("{strategy} · 每手 {simulations} 次模拟", { strategy, simulations: specialist.simulations });
      } else if (specialist.mode === "direct") mode = t(modes.direct);
    } else if (specialist) {
      name = Number.isSafeInteger(specialist.selfplay_round)
        ? roundModelName(group, specialist.selfplay_round, t)
        : `${architectureName} · ${t("挡墙专项")}`;
      mode = t(modes[specialist.mode] ?? specialist.mode);
    } else if (architecture) {
      name = `${architectureName} ${variant === "mcts-64" ? "Level 5" : variant.replace(/^level(\d+)$/, "Level $1")}`;
      mode = t(variant === "mcts-64" ? "全局 MCTS" : "直接选招");
    }
    return { id, rank: index + 1, elo, name, mode, group, specialist };
  });
}
