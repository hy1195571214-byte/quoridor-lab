import React from "react";
import { CheckCircleIcon, ClockIcon, MinusCircleIcon, PauseCircleIcon } from "@heroicons/react/24/outline";
import { courseStageRuns } from "../game/training.js";

function Stage({ title, tasks, t }) {
  const completed = tasks.filter(task => task.state === "done").length;
  return <section className="training-stage" aria-label={title}>
    <div className="training-stage-heading"><h3>{title}</h3>
      <span>{t("{done}/{total} 项完成", { done: completed, total: tasks.length })}</span>
    </div>
    <progress value={completed} max={tasks.length} aria-label={title} />
    <ul>{tasks.map(({ label, detail, state = "pending" }) => {
      const Icon = { done: CheckCircleIcon, active: ClockIcon, paused: PauseCircleIcon, pending: MinusCircleIcon }[state];
      return <li key={label} className={`training-task is-${state}`}>
        <Icon aria-hidden="true" />
        <div><strong>{label}</strong>{detail && <small>{detail}</small>}</div>
        <span className="training-task-status">{t({done: "已完成", active: "进行中", paused: "已暂停", pending: "待开始"}[state])}</span>
      </li>;
    })}</ul>
  </section>;
}

export default function TrainingRoadmap({ runs, demonstrations, course, onSelectRun, navigate, t }) {
  const groups = new Map();
  for (const run of runs.filter(item => item.kind === "phase1" && !item.level1)) {
    const group = groups.get(run.batch) ?? [];
    group.push(run);
    groups.set(run.batch, group);
  }
  const both = (group, predicate) => ["mlp", "cnn32"].every(architecture =>
    group.some(run => run.architecture === architecture && predicate(run)));
  const ready = run => run.status === "completed" && run.ppo_done > 0 && run.checkpoint_saved;
  const groupsByBatch = Array.from(groups.values());
  const pilot = groupsByBatch.find(group => both(group, ready));
  const warm = groupsByBatch.some(group => both(group, run => run.warm_start_saved));
  const active = runs.some(run => run.kind === "phase1" && !run.level1 && run.status === "training");
  const phase2 = course?.phase2;
  const phase3 = course?.phase3;
  const phase3Loop = course?.phase3_loop;
  const latestSelfPlayEvaluation = phase3?.results ? phase3
    : phase3Loop?.latest_evaluation ?? phase3Loop?.last_completed;
  const phase3Trained = ["trained", "evaluating", "evaluated"].includes(phase3?.resume_status ?? phase3?.status);
  const selectedArena = course?.selected_full_arena;
  const fullArena = ["running", "completed"].includes(selectedArena?.status) ? selectedArena : course?.wall_full_arena;
  const level1 = runs.filter(run => run.level1 && (run.phase1_level ?? 1) === 1 && !run.comparison_arm);
  const comparison = runs.filter(run => run.comparison_arm);
  const demo = demonstrations.find(item => item.batch === pilot?.[0]?.batch) ?? demonstrations[0];
  const pilotRuns = pilot ? ["mlp", "cnn32"].map(architecture =>
    pilot.find(run => run.architecture === architecture && ready(run))) : [];
  const stage1 = [
    { label: t("生成本地搜索示范"), state: demo ? "done" : "pending",
      detail: demo && t("{games} 局 · 训练 {train} · 验证 {validation}", demo) },
    { label: t("MLP / CNN32 模仿暖启动"), state: warm ? "done" : active ? "active" : "pending" },
    { label: t("MLP / CNN32 PPO 试跑"), state: pilot ? "done" : active ? "active" : "pending",
      detail: pilotRuns.length > 0 && <span className="training-task-links">
        {pilotRuns.map(run => <button key={run.id} type="button" onClick={() => onSelectRun(run.id)}>
          {run.architecture.toUpperCase()} · {run.ppo_done}/{run.ppo_total ?? run.ppo_done}
        </button>)}
      </span> },
    { label: t("正式训练与多种子比较"), state: level1.some(run => run.status === "training") ? "active" : "pending",
      detail: level1.length ? <span className="training-task-links">
        {level1.map(run => <button key={run.id} type="button" onClick={() => onSelectRun(run.id)}>
          {run.architecture.toUpperCase()} · {run.ppo_done}/{run.ppo_total ?? "—"}
        </button>)}
      </span> : t("两种架构各 3 个独立种子") },
    ...(comparison.length ? [{
      label: t("Random 专项训练与对照"),
      state: ["random", "control"].every(arm => both(comparison, run => run.comparison_arm === arm && ready(run)))
        ? "done" : comparison.some(run => run.status === "training") ? "active" : "pending",
      detail: <span className="training-task-links">
        {comparison.map(run => <button key={run.id} type="button" onClick={() => onSelectRun(run.id)}>
          {run.architecture.toUpperCase()} · {t(run.comparison_arm === "random" ? "专项组" : "对照组")} · {run.game_units && !run.qualified
            ? t("{done}/{total} 盘", { done: run.game_units.completed, total: run.game_units.next_evaluation })
            : `${run.ppo_done}/${run.ppo_total ?? "—"}`}
        </button>)}
      </span>,
    }] : []),
    { label: t("固定 Arena 与 Elo 评估") },
  ];
  const courseTasks = course?.stages?.map(stage => {
    const stageRuns = courseStageRuns(stage, runs);
    const activeRun = stageRuns.some(({ run }) => run?.status === "training");
    const courseState = stage.status === "training" ? { training: "active", paused: "paused" }[course.status] : undefined;
    const state = stage.status === "qualified" ? "done" : activeRun ? "active" : courseState ?? "pending";
    return {
      label: `Level ${stage.level} · ${t(stage.name)}`,
      state,
      detail: <span className="training-task-links">
        {stageRuns.map(({ architecture, id, run, independent }) => {
          if (!run) return <span key={id}>{architecture.toUpperCase()}</span>;
          const units = run.game_units;
          const progress = run.qualified ? t(run.gate_adjustment_reason ? "调整后通过" : "已达标")
            : units ? t("{done}/{total} 盘", { done: units.completed, total: units.next_evaluation })
            : `${run.ppo_done}/${run.ppo_total ?? "—"}`;
          return <button key={id} type="button" onClick={() => onSelectRun(id)}>
            {architecture.toUpperCase()} · {independent && `${t("独立训练")} · `}{progress}
          </button>;
        })}
      </span>,
    };
  });
  if (courseTasks) {
    const arenaProgress = course.arena_progress;
    courseTasks.push({ label: t("最终 Arena 与 Elo 排行"),
      state: course.status === "completed" ? "done" : course.status === "arena" ? "active" : "pending",
      detail: arenaProgress?.total_pairs ? t("{done}/{total} 个配对", {
        done: arenaProgress.completed_pairs, total: arenaProgress.total_pairs,
      }) : null });
  }
  return <aside className="training-panel training-roadmap" aria-label={t("训练任务清单")}>
    <h2>{t("训练任务清单")}</h2>
    <p className="training-roadmap-intro">{t("阶段完成进度")}</p>
    {fullArena && <div id="latest-full-arena" className="training-arena-summary">
      <a href="/arena" onClick={event => { event.preventDefault(); navigate("/arena"); }}>{t("最新完整 Arena 与 Elo 排行")} →</a>
      <p>{t("{done}/{total} 个配对", { done: fullArena.completed_pairs, total: fullArena.pairs })}</p>
    </div>}
    {courseTasks && <Stage title={t("Phase 1 · 逐级验收")} tasks={courseTasks} t={t} />}
    {course?.final?.ratings?.length > 0 && <details className="training-phase-replays">
      <summary>{t(fullArena ? "查看第一阶段 Elo 排行" : "查看最终 Elo 排行")}</summary>
      <ol>
        {course.final.ratings.map(([name, elo]) => <li key={name}>
          {name} · {elo.toLocaleString(undefined, { maximumFractionDigits: 1 })}
        </li>)}
      </ol>
    </details>}
    <Stage title={t("Phase 1 · 搜索示范与 PPO")} tasks={stage1} t={t} />
    <Stage title={t("Phase 2 · MCTS 推理")} t={t} tasks={[
      { label: t("冻结 PPO 权重并接入 MCTS"), state: phase2 ? "done" : "pending",
        detail: phase2 && `MLP #${phase2.checkpoints.mlp} · CNN #${phase2.checkpoints.cnn32}` },
      { label: t("比较 Elo 增益与决策耗时"), state: phase2?.status === "completed" ? "done" : phase2 ? "active" : "pending",
        detail: phase2 && t("{done}/{total} 个配对", { done: phase2.completed_matches, total: phase2.total_matches }) },
      ...(phase2?.full64_progress?.total ? [{ label: t("64 次模拟 · 完整 Arena 排行"),
        state: phase2.full64 ? "done" : "active",
        detail: t("{done}/{total} 个配对", phase2.full64_progress) }] : []),
    ]} />
    {phase2?.comparisons?.length > 0 && <details className="training-phase-replays">
      <summary>{t("MCTS 对同权重直接选招")}</summary>
      <div className="training-table-scroll"><table className="training-metrics-table">
        <thead><tr>{["模型", "搜索预算", "胜局", "截断", "对战 ΔElo", "平均毫秒/手"].map(label =>
          <th key={label}>{t(label)}</th>)}</tr></thead>
        <tbody>{phase2.comparisons.map(row => <tr key={`${row.arch}-${row.budget}`}>
          <td>{row.arch === "cnn32" ? "CNN" : "MLP"}</td>
          <td>{row.budget === "timed" ? `${phase2.matched_ms} ms` : row.budget}</td>
          <td>{row.wins}/{row.games}</td><td>{row.truncated}</td>
          <td>{row.delta > 0 ? "+" : ""}{row.delta.toFixed(1)}</td>
          <td>{(row.mean_ms ?? phase2.latency?.[row.arch]?.[row.budget]?.mean_ms)?.toFixed(1) ?? "—"}</td>
        </tr>)}</tbody>
      </table></div>
      {phase2.time_duel && <p>{t("每手 {ms} 毫秒直接交手", { ms: phase2.matched_ms })} · MLP {phase2.time_duel.wins}–{phase2.time_duel.losses} CNN · {t("截断")} {phase2.time_duel.truncated}</p>}
    </details>}
    {phase2?.full64 && <details className="training-phase-replays">
      <summary>{t("64 次模拟 · 完整 Arena 排行")}</summary>
      <p>{t("相对同权重原版的 Elo 变化")} · {["mlp", "cnn32"].map(arch => {
        const gain = phase2.full64.gains[arch];
        return `${arch === "mlp" ? "MLP" : "CNN"} ${gain > 0 ? "+" : ""}${gain.toFixed(1)}`;
      }).join(" · ")}</p>
      <ol>{phase2.full64.ratings.map(([name, elo]) => <li key={name}>{name} · {elo.toFixed(1)}</li>)}</ol>
    </details>}
    {course?.wall_mcts_revision && <details className="training-phase-replays">
      <summary>{t("下墙 MCTS · 改进后复测")}</summary>
      <div className="training-table-scroll"><table className="training-metrics-table">
        <thead><tr>{["模型", "直接选招 Elo", "原搜索 Elo", "修订后 Elo", "漏挡"].map(label =>
          <th key={label}>{t(label)}</th>)}</tr></thead>
        <tbody>{course.wall_mcts_revision.models.map(row => <tr key={row.arch}>
          <td>{row.arch === "cnn32" ? "CNN" : "MLP"}</td>
          <td>{row.direct.elo.toFixed(1)}</td><td>{row.legacy.elo.toFixed(1)}</td>
          <td>{row.guarded.elo.toFixed(1)}</td><td>{row.guarded.misses}/{row.guarded.opportunities}</td>
        </tr>)}</tbody>
      </table></div>
    </details>}
    {course?.wall_mcts && <details className="training-phase-replays">
      <summary>{t("下墙专项 · MCTS 对照")}</summary>
      <div className="training-table-scroll"><table className="training-metrics-table">
        <thead><tr>{["模型", "直接选招 Elo", "下墙 MCTS Elo", "漏挡"].map(label =>
          <th key={label}>{t(label)}</th>)}</tr></thead>
        <tbody>{course.wall_mcts.models.map(row => <tr key={row.arch}>
          <td>{row.arch === "cnn32" ? "CNN" : "MLP"}</td>
          <td>{row.direct_elo.toFixed(1)}</td><td>{row.mcts_elo.toFixed(1)}</td>
          <td>{row.misses}/{row.opportunities}</td>
        </tr>)}</tbody>
      </table></div>
    </details>}
    <Stage title={t("Phase 3 · AlphaZero 自我对弈")} t={t} tasks={[
      ...(phase3Loop ? [{ label: t("持续训练循环"),
        state: phase3?.status === "paused" ? "paused" : phase3Loop.status === "failed" ? "pending" : "active",
        detail: t({ running: "循环运行中", retrying: "正在重试", failed: "训练循环失败" }[phase3Loop.status]),
      }] : []),
      { label: t("生成搜索自我对弈数据"),
        state: !phase3 ? "pending" : phase3.resume_status === "selfplay" ? "paused"
          : phase3.status === "selfplay" ? "active" : "done",
        detail: phase3 && [
          t("第 {round} 轮 · {teacher}", {
            round: phase3.round, teacher: t(phase3.teacher === "az-repetition" ? "AlphaZero · 防重复搜索"
              : phase3.teacher === "guarded" ? "新版下墙 MCTS" : "全局 MCTS"),
          }),
          ...["mlp", "cnn32"].map(arch =>
            `${arch === "mlp" ? "MLP" : "CNN"} ${phase3.selfplay?.[arch]?.games ?? 0}/${phase3.games_per_arch}`),
        ].join(" · ") },
      { label: t("训练自我博弈权重"),
        state: phase3Trained ? "done" : phase3?.resume_status === "training" ? "paused"
          : phase3?.status === "training" ? "active" : "pending" },
      ...(phase3Loop?.round_evaluation === "level_benchmark" ? [{ label: t("固定对手 Elo"),
        state: course.az_benchmark?.status === "running" ? "active" : course.az_benchmark?.history?.length ? "done" : "pending",
        detail: t("每 {rounds} 轮对阵阶段模型与三档搜索", { rounds: phase3Loop.benchmark_interval }),
      }] : phase3Loop?.round_evaluation === "milestone" ? [{ label: t("完整 Arena Elo"),
        state: fullArena?.status === "running" ? "active" : "pending",
        detail: t("每 {rounds} 轮进行一次完整 Arena", { rounds: phase3Loop.full_arena_interval }),
      }] : [{ label: t("独立验收 Elo"),
        state: phase3?.status === "evaluated" ? "done"
          : phase3?.resume_status === "evaluating" ? "paused"
          : phase3?.status === "evaluating" ? "active" : "pending",
        detail: phase3?.evaluation && t("{done}/{total} 个配对", phase3.evaluation) }]),
    ]} />
    {latestSelfPlayEvaluation?.results && <details className="training-phase-replays" open>
      <summary>{t("自我博弈第 {round} 轮 · 独立验收", { round: latestSelfPlayEvaluation.round })}</summary>
      <div className="training-table-scroll"><table className="training-metrics-table">
        <thead><tr>{["模型", "选招方式", "Elo", "对战 ΔElo", "漏挡", "截断", "验收"].map(label =>
          <th key={label}>{t(label)}</th>)}</tr></thead>
        <tbody>{Object.entries(latestSelfPlayEvaluation.results).flatMap(([arch, variants]) =>
          Object.entries(variants).map(([mode, row]) => <tr key={`${arch}-${mode}`}>
            <td>{arch === "mlp" ? "MLP" : "CNN"}</td>
            <td>{t({ direct: "直接选招", global: "全局 MCTS", guarded: "新版下墙 MCTS" }[mode])}</td>
            <td>{row.elo.toFixed(1)}</td><td>{row.delta_elo > 0 ? "+" : ""}{row.delta_elo.toFixed(1)}</td>
            <td>{row.misses}/{row.opportunities}</td><td>{row.truncated}</td>
            <td>{t(row.promoted ? "已达标" : "未达标")}</td>
          </tr>))}
        </tbody>
      </table></div>
    </details>}
  </aside>;
}
