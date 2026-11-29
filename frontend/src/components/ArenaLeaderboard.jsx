import React, { useEffect, useLayoutEffect, useState } from "react";
import { ArrowLeftIcon, ArrowPathIcon, TrophyIcon } from "@heroicons/react/24/outline";
import { arenaEntries, arenaIsRunning, arenaStandings, fixedOpponentRows, selfplayStandings } from "../game/arena.js";
import { LanguageSelector, useLanguage } from "../i18n.jsx";
import "./ArenaLeaderboard.css";

const api = location.protocol === "file:" ? "http://127.0.0.1:8765" : "/api";
const publishedArena = "/arena-results.json";
const filters = [
  ["all", "全部选手"],
  ["cnn32", "CNN"],
  ["mlp", "MLP"],
  ["baseline", "基准对手"],
];

async function readArena(options) {
  let course;
  try {
    let response = await fetch(`${api}/training/arena`, options);
    if (response.status === 404) response = await fetch(`${api}/training/runs`, options);
    if (!response.ok) throw new Error(String(response.status));
    ({ phase1_course: course } = await response.json());
  } catch (error) {
    if (options.signal.aborted || location.protocol === "file:") throw error;
  }
  if (course || location.protocol === "file:") return course;
  const response = await fetch(publishedArena, options);
  if (!response.ok) throw new Error(String(response.status));
  const { standings } = await response.json();
  return { selected_full_arena: standings };
}

export default function ArenaLeaderboard({ navigate }) {
  const { t, locale } = useLanguage();
  const [course, setCourse] = useState(null);
  const [status, setStatus] = useState("loading");
  const [refresh, setRefresh] = useState(0);
  const [filter, setFilter] = useState("all");
  const [selectedRound, setSelectedRound] = useState(null);

  useLayoutEffect(() => {
    window.scrollTo(0, 0);
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    let timer;
    let keepPolling = false;

    async function read() {
      try {
        const next = await readArena({ signal: controller.signal, cache: "no-cache" });
        if (controller.signal.aborted) return;
        setCourse(next);
        setStatus("ready");
        keepPolling = arenaIsRunning(next);
      } catch {
        if (!controller.signal.aborted) setStatus("error");
      } finally {
        if (keepPolling && !controller.signal.aborted) timer = setTimeout(read, 8000);
      }
    }

    setStatus("loading");
    read();
    return () => { controller.abort(); clearTimeout(timer); };
  }, [refresh]);

  const standings = arenaStandings(course);
  const entries = arenaEntries(standings, t);
  const visible = entries.filter(row => filter === "all" || row.group === filter);
  const leader = entries[0];
  const elo = new Intl.NumberFormat(locale, { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  const eloChange = new Intl.NumberFormat(locale, { minimumFractionDigits: 2, maximumFractionDigits: 2, signDisplay: "exceptZero" });
  const number = new Intl.NumberFormat(locale);
  const percent = new Intl.NumberFormat(locale, { style: "percent", maximumFractionDigits: 1 });
  const progress = standings.progress;
  const selfplay = selfplayStandings(course, selectedRound, t);
  const rankedRound = standings.status === "completed" ? standings.selfplay_round : null;
  const benchmark = course?.az_benchmark;
  const interval = course?.phase3_loop?.benchmark_interval;
  const opponentRows = fixedOpponentRows(course, t);
  const benchmarkRound = benchmark?.history?.[0]?.round;

  return (
    <main className="arena-page with-sidebar">
      <div className="arena-shell">
        <header className="arena-navigation">
          <a href="/training" onClick={event => {
            if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
            event.preventDefault();
            navigate("/training");
          }}><ArrowLeftIcon aria-hidden="true" />{t("训练看板")}</a>
          <div>
            <LanguageSelector className="arena-language" />
            <button type="button" className="arena-refresh" disabled={status === "loading"}
              onClick={() => setRefresh(value => value + 1)}>
              <ArrowPathIcon aria-hidden="true" />{t("刷新排行")}
            </button>
          </div>
        </header>

        <section className="arena-hero" aria-labelledby="arena-title">
          <div className="arena-hero-copy">
            {standings.round && <p className="arena-round"><span />{Number.isSafeInteger(rankedRound)
              ? t("完整 Arena · 第 {round} 轮", { round: rankedRound })
              : t(standings.round)}</p>}
            <h1 id="arena-title">{t("Arena Elo 排行")}</h1>
            <p>{t("同一批开局换色对弈，以 BFS 为 1500 分。")}</p>
            {leader && <dl className="arena-facts">
              <div><dt>{t("参赛选手")}</dt><dd>{number.format(entries.length)}</dd></div>
              {standings.games > 0 && <div><dt>{t("累计对局")}</dt><dd>{number.format(standings.games)}</dd></div>}
              {standings.pairs > 0 && <div><dt>{t("配对")}</dt><dd>{number.format(standings.pairs)}</dd></div>}
              {standings.games_per_pair > 0 && <div>
                <dt>{t("每组对局")}</dt><dd>{number.format(standings.games_per_pair)}</dd>
              </div>}
            </dl>}
          </div>
          {leader && <div className="arena-leader">
            <span className="arena-leader-label"><TrophyIcon aria-hidden="true" />{t("当前榜首")}</span>
            <strong className="arena-leader-elo">{elo.format(leader.elo)}</strong>
            <span className="arena-leader-name">{leader.name}</span>
            {leader.mode && <span className="arena-leader-mode">{leader.mode}</span>}
          </div>}
        </section>

        {progress && <p className="arena-message" role="status">
          {progress.completed_pairs === progress.pairs
            ? t("已完成 {total} 个配对，正在校验棋谱。", { total: progress.pairs })
            : t(Number.isSafeInteger(progress.selfplay_round)
              ? "第 {round} 轮完整 Arena 进行中 · {done}/{total} 个配对"
              : "新一轮 Arena 进行中 · {done}/{total} 个配对",
            { round: progress.selfplay_round, done: progress.completed_pairs, total: progress.pairs })}
        </p>}
        {status === "error" && <p className="arena-message is-error" role="alert">
          {t("训练服务连接失败，请检查本地 API 服务。")}
        </p>}
        {course?.selected_full_arena?.status === "failed" && <p className="arena-message is-error" role="alert">
          {t("本轮循环赛未完成。")}
        </p>}
        {!leader && status === "loading" && <p className="arena-message" role="status">{t("正在读取 Arena 排行…")}</p>}
        {!leader && status === "ready" && !progress && <p className="arena-message">{t("暂无已完成的 Arena 排行。")}</p>}

        {leader && <section className="arena-rankings" aria-labelledby="arena-rankings-title">
          <header className="arena-table-header">
            <h2 id="arena-rankings-title">{t("完整排名")}</h2>
            <div className="arena-filters" role="group" aria-label={t("筛选参赛选手")}>
              {filters.map(([key, label]) => <button key={key} type="button" aria-pressed={filter === key}
                onClick={() => setFilter(key)}>{t(label)}</button>)}
            </div>
          </header>
          {visible.length ? <div className="arena-table-scroll">
            <table>
              <thead><tr>
                <th scope="col">{t("排名")}</th>
                <th scope="col">{t("选手")}</th>
                <th scope="col">Elo</th>
                <th scope="col">{t("胜率")}</th>
                <th scope="col">{t("漏挡")}</th>
                <th scope="col">{t("截断")}</th>
              </tr></thead>
              <tbody>{visible.map(row => <tr key={row.id} className={row.rank === 1 ? "is-leader" : undefined}>
                <td><span className="arena-rank-number">{row.rank}</span></td>
                <th scope="row">
                  <span className="arena-entrant">{row.name}</span>
                  {row.mode && <span className="arena-entrant-mode">{row.mode}</span>}
                </th>
                <td className="arena-elo">{elo.format(row.elo)}</td>
                <td>{row.specialist?.games > 0 ? percent.format(row.specialist.wins / row.specialist.games) : "—"}</td>
                <td className={row.specialist?.opportunities > 0 && row.specialist.misses === 0 ? "arena-zero" : undefined}>
                  {row.specialist?.opportunities > 0 ? `${number.format(row.specialist.misses)}/${number.format(row.specialist.opportunities)}` : "—"}
                </td>
                <td className={row.specialist?.truncated === 0 ? "arena-zero" : undefined}>
                  {Number.isFinite(row.specialist?.truncated) ? number.format(row.specialist.truncated) : "—"}
                </td>
              </tr>)}</tbody>
            </table>
          </div> : <p className="arena-message">{t("该筛选下暂无选手。")}</p>}
          {visible.some(row => !row.specialist) && <p className="arena-table-note">{t("— 表示该项暂无记录。")}</p>}
        </section>}

        {interval && <section className="arena-rankings arena-selfplay" aria-labelledby="arena-benchmark-title">
          <header className="arena-table-header"><div>
            <h2 id="arena-benchmark-title">{t("固定对手 Elo")}</h2>
            <p>{t("每 {rounds} 轮对阵阶段模型与三档搜索", { rounds: interval })}</p>
          </div></header>
          {benchmark?.status === "running" && <p role="status">{t("第 {round} 轮 · {done}/{total} 个配对", {
            round: benchmark.round, done: benchmark.completed_pairs, total: benchmark.total_pairs })}</p>}
          {!benchmark?.history?.length && benchmark?.status !== "running" &&
            <p className="arena-message">{t("首次评估在第 {round} 轮", { round: interval })}</p>}
          {benchmark?.history?.length > 0 && <div className="arena-table-scroll"><table>
            <thead><tr>{["轮次", "MLP Elo", "CNN Elo", "累计对局"].map(label =>
              <th key={label} scope="col">{t(label)}</th>)}</tr></thead>
            <tbody>{benchmark.history.map(row => <tr key={row.round}>
              <th scope="row">{row.round}</th><td>{elo.format(row.models.mlp.elo)}</td>
              <td>{elo.format(row.models.cnn32.elo)}</td><td>{number.format(row.games)}</td>
            </tr>)}</tbody>
          </table></div>}
          {opponentRows.length > 0 &&
            <div className="arena-table-scroll"><table>
              <caption className="arena-table-note">{benchmarkRound
                ? t("第 {round} 轮分对手战绩", { round: benchmarkRound }) : t("固定对手 Elo")}</caption>
              <thead><tr>{["对手", "基准 Elo", ...(benchmarkRound ? ["MLP 胜 / 负 / 截断", "CNN 胜 / 负 / 截断"] : [])].map(label =>
                <th key={label} scope="col">{t(label)}</th>)}</tr></thead>
              <tbody>{opponentRows.map(opponent => <tr key={opponent.id}>
                <th scope="row">{opponent.name}</th>
                <td className="arena-elo">{Number.isFinite(opponent.elo) ? elo.format(opponent.elo) : "—"}</td>
                {benchmarkRound && ["mlp", "cnn32"].map(arch => {
                  const score = opponent[arch];
                  return <td key={arch}>{score ? `${score.wins} / ${score.losses} / ${score.truncated}` : "—"}</td>;
                })}
              </tr>)}</tbody>
            </table></div>}
        </section>}
        {selfplay.round && <section className="arena-rankings arena-selfplay" aria-labelledby="arena-selfplay-title">
          <header className="arena-table-header">
            <div>
              <h2 id="arena-selfplay-title">{t("自我博弈轮次 Elo")}</h2>
              <p>{Number.isFinite(selfplay.round.games)
                ? t("{games} 局验收 · Elo 变化相对当轮基准", { games: number.format(selfplay.round.games) })
                : t("Elo 变化相对当轮基准")}</p>
            </div>
            <label className="arena-round-picker">
              <span>{t("轮次")}</span>
              <select value={selectedRound === selfplay.round.round ? selectedRound : ""}
                onChange={event => setSelectedRound(event.target.value === "" ? null : Number(event.target.value))}>
                <option value="">{t("跟随最新")}</option>
                {selfplay.rounds.map(({ round }) => <option value={round} key={round}>{t("第 {round} 轮", { round })}</option>)}
              </select>
            </label>
          </header>
          <div className="arena-table-scroll">
            <table>
              <thead><tr>
                <th scope="col">{t("选手")}</th>
                <th scope="col">Elo</th>
                <th scope="col">{t("Elo 变化")}</th>
                <th scope="col">{t("漏挡")}</th>
                <th scope="col">{t("截断")}</th>
                <th scope="col">{t("验收")}</th>
              </tr></thead>
              <tbody>{selfplay.entries.map(row => <tr key={row.id}>
                <th scope="row">
                  <span className="arena-entrant">{row.name}</span>
                  <span className="arena-entrant-mode">{row.modeName}</span>
                </th>
                <td className="arena-elo">{elo.format(row.elo)}</td>
                <td>{Number.isFinite(row.delta_elo) ? eloChange.format(row.delta_elo) : "—"}</td>
                <td className={row.opportunities > 0 && row.misses === 0 ? "arena-zero" : undefined}>
                  {Number.isFinite(row.misses) && Number.isFinite(row.opportunities)
                    ? `${number.format(row.misses)}/${number.format(row.opportunities)}` : "—"}
                </td>
                <td className={row.truncated === 0 ? "arena-zero" : undefined}>
                  {Number.isFinite(row.truncated) ? number.format(row.truncated) : "—"}
                </td>
                <td className={row.promoted === true ? "arena-zero" : undefined}>
                  {typeof row.promoted === "boolean" ? t(row.promoted ? "达标" : "未达标") : "—"}
                </td>
              </tr>)}</tbody>
            </table>
          </div>
        </section>}

      </div>
    </main>
  );
}
