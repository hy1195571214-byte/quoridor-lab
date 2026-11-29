import { message } from "./translations.js";
import { useLanguage, LanguageSelector } from "./i18n.jsx";
import React, {
  useCallback,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import {
  ArrowDownTrayIcon,
  ArrowLeftIcon,
  ArrowPathIcon,
  ArrowUturnLeftIcon,
  ArrowsUpDownIcon,
  Bars3Icon,
  BookOpenIcon,
  CheckIcon,
  ChevronLeftIcon,
  ChevronRightIcon,
  ChevronDownIcon,
  EllipsisHorizontalIcon,
  FlagIcon,
  HomeIcon,
  LinkIcon,
  PauseIcon,
  PlayIcon,
  SpeakerWaveIcon,
  SpeakerXMarkIcon,
  TrashIcon,
  XMarkIcon,
  Cog6ToothIcon,
  ChartBarIcon,
  TrophyIcon,
} from "@heroicons/react/24/outline";
import {
  BackwardIcon,
  ForwardIcon,
  PlayIcon as PlaySolidIcon,
  PauseIcon as PauseSolidIcon,
} from "@heroicons/react/24/solid";
import Board from "./components/Board.jsx";
import ResultCard from "./components/ResultCard.jsx";
import ClipDialog from "./components/ClipDialog.jsx";
import Lobby from "./components/Lobby.jsx";
import TrainingDashboard from "./components/TrainingDashboard.jsx";
import ArenaLeaderboard from "./components/ArenaLeaderboard.jsx";
import { applyAction, notation, replay } from "./game/rules.js";
import { agentRegistry, createAgentRunner, httpAgent } from "./game/agents.js";
import {
  SEARCH_DIFFICULTIES,
  normalizeSearchDifficulty,
  resolveSearchEndpoint,
  savedSearchDifficulty,
} from "./game/searchDifficulty.js";
import {
  createRecord,
  decodeShare,
  encodeShare,
  exportRecord,
  parseRecord,
  replaySelection,
  replaySamples,
} from "./game/record.js";
import {
  playMoveSound,
  readPreference,
  writePreference,
} from "./game/preferences.js";
import "./styles.css";

const apiBase = location.protocol === "file:" ? "http://127.0.0.1:8765" : "/api";
const modelStrategies = ["mlp", "cnn"];
const remoteStrategies = [...modelStrategies, "search"];
const defaultEndpoints = Object.fromEntries(
  remoteStrategies.map(id => [id, `${apiBase}/agents/${id}/move`]),
);
for (const id of remoteStrategies)
  agentRegistry.register(id, httpAgent(defaultEndpoints[id]));
const selectedRun = "selected310-cnn32-seed0";
agentRegistry.register(selectedRun, httpAgent(`http://127.0.0.1:8766/agents/${selectedRun}/move`));
const strategyNames = {
  [selectedRun]: "精选 310 盘 · CNN32",
  shortest: "最短路基线",
  random: "随机基线",
  mlp: "MLP",
  cnn: "CNN",
  search: "搜索型 AI",
};
function currentStrategy(id) {
  if (id === "dl") return "mlp";
  if (id === "rl") return "cnn";
  return id;
}
const recordsKey = "quoridor.saved-records.v1";
const legacyRecordsKey = "barricade.saved-records.v1";
function currentRoute() {
  return location.protocol === "file:"
    ? location.hash.slice(1) || "/"
    : location.pathname + location.search;
}
function routeParts() {
  const route = currentRoute();
  const at = route.indexOf("?");
  return {
    pathname: at < 0 ? route : route.slice(0, at),
    search: at < 0 ? "" : route.slice(at),
  };
}
function shareUrl(route) {
  return location.protocol === "file:"
    ? `${location.href.split("#")[0]}#${route}`
    : new URL(route, location.origin).href;
}
function readRecords() {
  try {
    const list = JSON.parse(
      localStorage.getItem(recordsKey) ??
        localStorage.getItem(legacyRecordsKey) ??
        "[]",
    );
    return Array.isArray(list)
      ? list.flatMap((item) => {
          try {
            return [{ ...item, record: parseRecord(item.record) }];
          } catch {
            return [];
          }
        })
      : [];
  } catch {
    return [];
  }
}
const errorMessages = {
  crossing: "路障不能交叉。",
  overlap: "路障不能重叠。",
  "blocks-path": "必须给双方保留一条通往终点的路径。",
  "no-walls": "没有剩余路障了。",
  "game-over": "对局已经结束。",
};
const emptySelection = { cursor: -1, branchId: null, branchCursor: -1 };

function IconButton({ icon: Icon, label, ...props }) {
  return (
    <button className="icon-button" title={label} aria-label={label} {...props}>
      <Icon />
    </button>
  );
}

function AnalysisIcon() {
  return (
    <svg
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="2"
      strokeLinecap="round"
      strokeLinejoin="round"
      aria-hidden="true"
    >
      <path d="M3 17l5-6 4 4 8-9" />
      <path d="M15 6h5v5" />
    </svg>
  );
}

function Modal({ title, onClose, children, wide = false }) {
  const { t } = useLanguage();
  const panel = useRef(null);
  useEffect(() => {
    const previous = document.activeElement;
    panel.current?.querySelector("button, input, textarea, select")?.focus();
    function handleKey(event) {
      if (event.key === "Escape") onClose();
      if (event.key !== "Tab") return;
      const elements = [
        ...panel.current.querySelectorAll(
          'button:not(:disabled), input, textarea, select, [tabindex="0"]',
        ),
      ];
      if (!elements.length) return;
      if (event.shiftKey && document.activeElement === elements[0]) {
        event.preventDefault();
        elements.at(-1).focus();
      }
      if (!event.shiftKey && document.activeElement === elements.at(-1)) {
        event.preventDefault();
        elements[0].focus();
      }
    }
    document.addEventListener("keydown", handleKey);
    return () => {
      document.removeEventListener("keydown", handleKey);
      previous?.focus();
    };
  }, []);
  return (
    <div
      className="modal-backdrop"
      onMouseDown={(event) => event.target === event.currentTarget && onClose()}
    >
      <section
        ref={panel}
        className={`modal ${wide ? "wide-modal" : ""}`}
        role="dialog"
        aria-modal="true"
        aria-label={title}
      >
        <header className="modal-header">
          <h2>{title}</h2>
          <IconButton icon={XMarkIcon} label={t("关闭")} onClick={onClose} />
        </header>
        <div className="modal-body">{children}</div>
      </section>
    </div>
  );
}

function Sidebar({ navigate, path }) {
  const { t } = useLanguage();
  return (
    <aside className="sidebar">
      <a
        className="brand"
        href="/"
        onClick={(event) => {
          event.preventDefault();
          navigate("/");
        }}
      >
        <img src="/source-assets/favicon.svg" alt="" />
        <strong>Quoridor Lab</strong>
      </a>
      <nav>
        {[[HomeIcon, t("对局"), "/"], [ChartBarIcon, t("训练看板"), "/training"], [TrophyIcon, t("Arena Elo 排行"), "/arena"]].map(([Icon, text, href]) => (
          <a
            key={href}
            className={path === href ? "active" : ""}
            aria-current={path === href ? "page" : undefined}
            href={href}
            onClick={(event) => {
              event.preventDefault();
              navigate(href);
            }}
          >
            <Icon />
            {text}
          </a>
        ))}
      </nav>
      <nav className="sidebar-bottom">
        <a
          href="/rules"
          onClick={(event) => {
            event.preventDefault();
            navigate("/rules");
          }}
        >
          <BookOpenIcon />
          {t("玩法")}
        </a>
        <LanguageSelector />
        <a
          href="/settings"
          onClick={(event) => {
            event.preventDefault();
            navigate("/settings");
          }}
        >
          <Cog6ToothIcon />
          {t("设置")}
        </a>
      </nav>
    </aside>
  );
}

function MobileReplayHeader({ navigate }) {
  const { t } = useLanguage();
  const [open, setOpen] = useState(false);
  return (
    <header className="mobile-replay-header">
      <div className="mobile-replay-header-top">
        <button aria-label={t("回到大厅")} onClick={() => navigate("/")}>
          <img src="/source-assets/favicon.svg" alt="" />
        </button>
        <div className="mobile-header-actions">
          <LanguageSelector />
          <div className="menu-anchor">
            <IconButton
              icon={Bars3Icon}
              label={t("导航菜单")}
              aria-expanded={open}
              onClick={() => setOpen(!open)}
            />
            {open && (
              <div className="options-menu mobile-header-menu">
                <button onClick={() => navigate("/rules")}>{t("玩法")}</button>
                <button onClick={() => navigate("/settings")}>
                  {t("设置")}
                </button>
              </div>
            )}
          </div>
        </div>
      </div>
      <nav>
        <button onClick={() => navigate("/")}>{t("对局")}</button>
      </nav>
    </header>
  );
}

function PlayerCard({ player, state, name, highlighted }) {
  const { t } = useLanguage();
  return (
    <div className={`player-card ${highlighted ? "highlighted" : ""}`}>
      <div className="player-name">
        <span className={`player-dot player-${player}`} />
        {name}
        {highlighted && <span className="sr-only">{t("当前回合")}</span>}
      </div>
      <div className="wall-count">
        <span className="wall-ticks">
          {Array.from({ length: 10 }, (_, index) => (
            <i
              key={index}
              className={
                index < state.remaining[player - 1] ? `player-${player}` : ""
              }
            />
          ))}
        </span>
        <span>{state.remaining[player - 1]}/10</span>
      </div>
    </div>
  );
}

function Variation({ branch, branchId, selection, onBranch, onDeleteBranch }) {
  const { t } = useLanguage();
  return (
    <div
      className={`variation ${selection.branchId === branchId ? "selected-variation" : ""}`}
    >
      <span>(</span>
      {branch.moves.map((move, index) => {
        const ply = branch.anchor + 1 + index;
        const number = Math.floor(ply / 2) + 1;
        return (
          <React.Fragment key={index}>
            {(ply % 2 === 0 || index === 0) && (
              <span className="variation-number">
                {number}
                {ply % 2 ? "..." : "."}
              </span>
            )}
            <button
              className={`${ply % 2 ? "blue-move" : "red-move"} ${selection.branchId === branchId && selection.branchCursor === index ? "selected-move" : ""}`}
              onClick={() => onBranch(branchId, index)}
            >
              {move}
            </button>
          </React.Fragment>
        );
      })}
      <span>)</span>
      <IconButton
        icon={XMarkIcon}
        label={t("删除变化 {number}", { number: branchId + 1 })}
        onClick={() => onDeleteBranch(branchId)}
      />
    </div>
  );
}

function MoveList({
  record,
  selection,
  onMain,
  onBranch,
  onDeleteBranch,
  replaying,
}) {
  const { t } = useLanguage();
  const end = useRef(null);
  useEffect(() => {
    if (!replaying) end.current?.scrollIntoView({ block: "nearest" });
  }, [record.moves.length, replaying]);
  return (
    <div className="move-list" aria-label={t("棋谱")}>
      {!record.moves.length && <p className="empty-moves">{t("还没有走棋")}</p>}
      {Array.from(
        { length: Math.ceil(record.moves.length / 2) },
        (_, round) => (
          <React.Fragment key={round}>
            <div className="move-row">
              <span className="move-number">{round + 1}.</span>
              {[round * 2, round * 2 + 1].map((index) => (
                <button
                  key={index}
                  disabled={!record.moves[index]}
                  className={`${index % 2 ? "blue-move" : "red-move"} ${selection.branchId === null && selection.cursor === index ? "selected-move" : ""}`}
                  onClick={() => onMain(index)}
                >
                  {record.moves[index] || ""}
                </button>
              ))}
            </div>
            {record.variations.map(
              (branch, branchId) =>
                Math.floor(branch.anchor / 2) === round && (
                  <Variation
                    key={branchId}
                    {...{
                      branch,
                      branchId,
                      selection,
                      onBranch,
                      onDeleteBranch,
                    }}
                  />
                ),
            )}
          </React.Fragment>
        ),
      )}
      {record.variations.map(
        (branch, branchId) =>
          branch.anchor === -1 && (
            <Variation
              key={branchId}
              {...{ branch, branchId, selection, onBranch, onDeleteBranch }}
            />
          ),
      )}
      <div ref={end} />
    </div>
  );
}

function ImportForm({ onImport }) {
  const { t } = useLanguage();
  const [text, setText] = useState("");
  const [error, setError] = useState("");
  const submit = (value) => {
    try {
      let record;
      const input = value.trim();
      if (input.startsWith("{")) record = parseRecord(input);
      else if (input.includes("moves=") || input.includes("var=") || replaySamples.some(({ key }) => input.includes(`${key}=`)))
        record = decodeShare(input);
      else record = createRecord(input.split(/[\s,]+/).filter(Boolean));
      onImport(record);
    } catch (failure) {
      setError(message("棋谱无法载入。{error}", { error: failure.message }));
    }
  };
  return (
    <form
      onSubmit={(event) => {
        event.preventDefault();
        submit(text);
      }}
    >
      <label className="field-label" htmlFor="record-input">
        {t("粘贴棋谱、回放链接或 JSON")}
      </label>
      <textarea
        id="record-input"
        value={text}
        onChange={(event) => setText(event.target.value)}
        placeholder="e2,e8,he4"
        rows={6}
        required
      />
      <label className="file-input">
        {t("选择棋谱文件")}
        <input
          type="file"
          accept=".json,application/json"
          onChange={async (event) => {
            const file = event.target.files?.[0];
            if (!file) return;
            if (file.size > 128000) {
              setError("棋谱文件过大。");
              return;
            }
            submit(await file.text());
          }}
        />
      </label>
      {error && (
        <p className="error" role="alert">
          {t(error)}
        </p>
      )}
      <button className="primary full-width" type="submit">
        {t("载入棋谱")}
      </button>
    </form>
  );
}

export default function App() {
  const { t, locale } = useLanguage();
  const [locationKey, setLocationKey] = useState(currentRoute());
  const path = locationKey.split("?")[0];
  const isReplay = path === "/analysis";
  const query = new URLSearchParams(locationKey.split("?")[1]);
  const sampleCollection = replaySamples.find(({ key }) => query.has(key));
  const [record, setRecord] = useState(() => {
    try {
      return routeParts().pathname === "/analysis"
        ? decodeShare(routeParts().search)
        : createRecord();
    } catch {
      return createRecord();
    }
  });
  const [selection, setSelection] = useState(() => replaySelection(record, routeParts().search));
  const [muted, setMuted] = useState(() => readPreference("muted", false));
  const [light, setLight] = useState(() => readPreference("light", false));
  const [rack, setRack] = useState(() => readPreference("rack", false));
  const [rackExpanded, setRackExpanded] = useState(() =>
    readPreference("rackExpanded", false),
  );
  const [flipped, setFlipped] = useState(false);
  const [menu, setMenu] = useState(false);
  const [modal, setModal] = useState(null);
  const [notice, setNotice] = useState("");
  const [confirmResign, setConfirmResign] = useState(false);
  const [computerStarted, setComputerStarted] = useState(false);
  const [savedRecords, setSavedRecords] = useState(readRecords);
  const savedId = useRef(null);
  const [endpoints, setEndpoints] = useState(() => ({
    ...defaultEndpoints,
    ...readPreference("agentEndpoints", {}),
  }));
  const [human, setHuman] = useState(1);
  const [strategy, setStrategy] = useState("shortest");
  const [searchDifficulty, setSearchDifficulty] = useState(() =>
    normalizeSearchDifficulty(
      readPreference("searchDifficulty", savedSearchDifficulty({ endpoints })),
    ),
  );
  const searchEndpoint = resolveSearchEndpoint(endpoints, searchDifficulty, apiBase);
  const [thinking, setThinking] = useState(false);
  const [aiError, setAiError] = useState("");
  const [retry, setRetry] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(1);
  const [dragKind, setDragKind] = useState(null);
  const [dragPosition, setDragPosition] = useState(null);
  const [dragTarget, setDragTarget] = useState(null);
  const [suggestion, setSuggestion] = useState(null);
  const runner = useRef(createAgentRunner(agentRegistry));
  const analysisRunner = useRef(createAgentRunner(agentRegistry));
  const resignTimer = useRef(null);
  const dragTimer = useRef(null);
  const dragCleanup = useRef(null);
  const gameLayoutRef = useRef(null);
  const computerRoute = path === "/computer" || path === "/computer/intro";
  const isComputer = computerRoute && computerStarted;
  const isGame = path === "/local" || isComputer || isReplay;
  const branch =
    selection.branchId === null ? null : record.variations[selection.branchId];
  const displayedMoves = isReplay
    ? branch
      ? [
          ...record.moves.slice(0, branch.anchor + 1),
          ...branch.moves.slice(0, selection.branchCursor + 1),
        ]
      : record.moves.slice(0, selection.cursor + 1)
    : record.moves;
  const state = useMemo(
    () => replay(displayedMoves),
    [displayedMoves.join(",")],
  );
  const finished = !isReplay && Boolean(record.result);
  const locked =
    finished ||
    thinking ||
    Boolean(aiError) ||
    (isComputer && state.turn !== human);
  function strategyLabel(id, difficulty = searchDifficulty) {
    id = currentStrategy(id);
    return id === "search"
      ? t("搜索型 AI · {difficulty}", {
          difficulty: t(SEARCH_DIFFICULTIES[normalizeSearchDifficulty(difficulty)]),
        })
      : t(strategyNames[id] || id);
  }
  const names = isComputer
    ? {
        [human]: t("你"),
        [3 - human]: t("电脑 · {strategy}", {
          strategy: strategyLabel(strategy),
        }),
      }
    : { 1: t("玩家 1"), 2: t("玩家 2") };
  const topPlayer = flipped ? 1 : 2;
  const bottomPlayer = 3 - topPlayer;
  const replayName = (player) => {
    const level = record.ai?.[player - 1];
    if (!level) return t("玩家 {player}", { player });
    const side = t(player === 1 ? "红方" : "蓝方");
    return `${side} · Barricade ${level[0].toUpperCase()}${level.slice(1)}`;
  };

  useLayoutEffect(() => {
    if (!isGame || isReplay) return;
    const layout = gameLayoutRef.current;
    const board = layout?.querySelector("[data-board-root]");
    const rack = layout?.querySelector(".mobile-rack");
    if (!layout || !board || !rack) return;
    let frame;
    const measure = () => {
      cancelAnimationFrame(frame);
      frame = requestAnimationFrame(() => {
        if (window.innerWidth >= 1024) return;
        const boardTop = board.getBoundingClientRect().top + window.scrollY;
        const fit = Math.max(
          260,
          Math.floor(window.innerHeight - boardTop - rack.offsetHeight - 118),
        );
        layout.style.setProperty("--mobile-board-fit", `${fit}px`);
      });
    };
    const observer = new ResizeObserver(measure);
    observer.observe(rack);
    window.addEventListener("resize", measure);
    measure();
    return () => {
      cancelAnimationFrame(frame);
      observer.disconnect();
      window.removeEventListener("resize", measure);
    };
  }, [isGame, isReplay]);

  useEffect(() => {
    for (const id of modelStrategies)
      agentRegistry.register(id, httpAgent(endpoints[id]?.trim() || defaultEndpoints[id]));
    if (searchEndpoint) agentRegistry.register("search", httpAgent(searchEndpoint));
  }, [endpoints, searchEndpoint]);
  useEffect(() => {
    writePreference("searchDifficulty", searchDifficulty);
  }, [searchDifficulty]);
  useEffect(() => {
    writePreference("muted", muted);
  }, [muted]);
  useEffect(() => {
    writePreference("light", light);
  }, [light]);
  useEffect(() => {
    writePreference("rack", rack);
  }, [rack]);
  useEffect(() => {
    writePreference("rackExpanded", rackExpanded);
  }, [rackExpanded]);
  useEffect(() => {
    if (notice) {
      const timer = setTimeout(() => setNotice(""), 4000);
      return () => clearTimeout(timer);
    }
  }, [notice]);
  useEffect(() => {
    const pop = () => {
      savedId.current = null;
      setModal(null);
      setMenu(false);
      setLocationKey(currentRoute());
      setComputerStarted(false);
      loadLocation();
    };
    addEventListener("popstate", pop);
    if (location.protocol === "file:") addEventListener("hashchange", pop);
    return () => {
      removeEventListener("popstate", pop);
      if (location.protocol === "file:") removeEventListener("hashchange", pop);
      runner.current.cancel();
      analysisRunner.current.cancel();
      clearTimeout(resignTimer.current);
      dragCleanup.current?.();
    };
  }, []);

  useEffect(() => {
    loadLocation();
  }, []);

  useEffect(() => {
    if (
      !(path === "/local" || isComputer) ||
      (!record.moves.length && !record.result && !savedId.current)
    )
      return;
    try {
      const clean = parseRecord(record);
      const id =
        savedId.current ||
        (globalThis.crypto?.randomUUID?.() ?? `${Date.now()}-${Math.random()}`);
      savedId.current = id;
      const entry = {
        id,
        updatedAt: Date.now(),
        mode: isComputer ? "computer" : "local",
        human,
        strategy,
        searchDifficulty,
        endpoints,
        record: clean,
      };
      const next = [entry, ...readRecords().filter((item) => item.id !== id)];
      localStorage.setItem(recordsKey, JSON.stringify(next));
      setSavedRecords(next);
    } catch {
      notify("对局记录保存失败，请检查浏览器存储空间。");
    }
  }, [record, path, isComputer, searchDifficulty]);
  function restoreRecord(entry) {
    try {
      const clean = parseRecord(entry.record);
      navigate(entry.mode === "computer" ? "/computer" : "/local");
      savedId.current = entry.id;
      if (entry.mode === "computer") {
        const savedStrategy = currentStrategy(entry.strategy);
        const id = Object.hasOwn(strategyNames, savedStrategy) ? savedStrategy : "shortest";
        const urls = { ...defaultEndpoints, ...(entry.endpoints || endpoints) };
        const level = savedSearchDifficulty(entry);
        setHuman(entry.human === 2 ? 2 : 1);
        setStrategy(id);
        setSearchDifficulty(level);
        setEndpoints(urls);
        const url = id === "search"
          ? resolveSearchEndpoint(urls, level, apiBase)
          : urls[id];
        if (remoteStrategies.includes(id) && url)
          agentRegistry.register(id, httpAgent(url));
        setComputerStarted(true);
      }
      setRecord(clean);
      setSelection({ ...emptySelection, cursor: clean.moves.length - 1 });
      notify("已恢复对局");
    } catch {
      notify("记录无效，无法恢复。");
    }
  }
  function deleteSaved(id) {
    const next = savedRecords.filter((item) => item.id !== id);
    try {
      localStorage.setItem(recordsKey, JSON.stringify(next));
      setSavedRecords(next);
      if (savedId.current === id) savedId.current = null;
    } catch {
      notify("删除失败，请检查浏览器存储。");
    }
  }

  function loadLocation() {
    dragCleanup.current?.();
    runner.current.cancel();
    analysisRunner.current.cancel();
    setPlaying(false);
    setConfirmResign(false);
    setAiError("");
    setSuggestion(null);
    setThinking(false);
    try {
      const route = routeParts();
      if (route.pathname === "/computer" && new URLSearchParams(route.search).get("opponent") === selectedRun) {
        setStrategy(selectedRun);
        setHuman(1);
        setComputerStarted(true);
      }
      const next =
        route.pathname === "/analysis"
          ? decodeShare(route.search)
          : createRecord();
      if (
        route.pathname === "/analysis" &&
        new URLSearchParams(route.search).has("game")
      )
        throw new Error(
          "此链接使用原站服务器对局编号，请导入其棋谱或 moves 回放链接。",
        );
      setRecord(next);
      setSelection(replaySelection(next, route.search));
    } catch (error) {
      setRecord(createRecord());
      setSelection(emptySelection);
      setNotice(error.message);
    }
  }
  function navigate(url) {
    dragCleanup.current?.();
    savedId.current = null;
    if (location.protocol === "file:") history.pushState(null, "", `#${url}`);
    else history.pushState(null, "", url);
    setLocationKey(currentRoute());
    setModal(null);
    setMenu(false);
    setComputerStarted(false);
    loadLocation();
  }
  function newGame() {
    savedId.current = null;
    dragCleanup.current?.();
    runner.current.cancel();
    setRecord(createRecord());
    setSelection(emptySelection);
    setAiError("");
    setThinking(false);
    setConfirmResign(false);
    setSuggestion(null);
    setRetry((value) => value + 1);
  }
  function notify(message) {
    setNotice("");
    requestAnimationFrame(() => setNotice(message));
  }
  function selectMain(cursor) {
    setPlaying(false);
    setSelection({ cursor, branchId: null, branchCursor: -1 });
    setSuggestion(null);
  }
  function selectBranch(branchId, branchCursor) {
    setPlaying(false);
    setSelection({
      cursor: record.variations[branchId].anchor,
      branchId,
      branchCursor,
    });
    setSuggestion(null);
  }
  function deleteBranch(branchId) {
    const anchor = record.variations[branchId].anchor;
    setRecord((previous) => ({
      ...previous,
      variations: previous.variations.filter((_, index) => index !== branchId),
    }));
    selectMain(anchor);
  }
  function handleAction(action) {
    if (!isReplay && locked) return;
    try {
      const next = applyAction(state, action);
      const move = notation(action);
      setConfirmResign(false);
      clearTimeout(resignTimer.current);
      setSuggestion(null);
      playMoveSound(muted, action.kind !== "move");
      if (!isReplay) {
        setRecord((previous) => ({
          ...previous,
          moves: next.history,
          result: next.winner ? { winner: next.winner, reason: "goal" } : null,
        }));
        setSelection({ ...emptySelection, cursor: next.history.length - 1 });
        return;
      }
      setPlaying(false);
      if (!branch && record.moves[selection.cursor + 1] === move) {
        selectMain(selection.cursor + 1);
        return;
      }
      if (branch && branch.moves[selection.branchCursor + 1] === move) {
        selectBranch(selection.branchId, selection.branchCursor + 1);
        return;
      }
      const prefix = branch
        ? branch.moves.slice(0, selection.branchCursor + 1)
        : [];
      const anchor = branch ? branch.anchor : selection.cursor;
      const extended = { anchor, moves: [...prefix, move] };
      if (branch && selection.branchCursor === branch.moves.length - 1) {
        setRecord((previous) => ({
          ...previous,
          variations: previous.variations.map((value, index) =>
            index === selection.branchId ? extended : value,
          ),
        }));
        setSelection((previous) => ({
          ...previous,
          branchCursor: previous.branchCursor + 1,
        }));
      } else {
        const branchId = record.variations.length;
        setRecord((previous) => ({
          ...previous,
          variations: [...previous.variations, extended],
        }));
        setSelection({
          cursor: anchor,
          branchId,
          branchCursor: extended.moves.length - 1,
        });
      }
    } catch (error) {
      if (error.code !== "illegal-move")
        notify(errorMessages[error.code] || error.message);
    }
  }
  function undo() {
    if (!record.moves.length || finished || thinking) return;
    const moves = record.moves.slice(0, -1);
    setRecord(createRecord(moves));
    setSelection({ ...emptySelection, cursor: moves.length - 1 });
    setConfirmResign(false);
  }
  function resign() {
    if (locked) return;
    if (!confirmResign) {
      setConfirmResign(true);
      clearTimeout(resignTimer.current);
      resignTimer.current = setTimeout(() => setConfirmResign(false), 4000);
      return;
    }
    setRecord((previous) => ({
      ...previous,
      result: { winner: 3 - state.turn, reason: "resign" },
    }));
    setConfirmResign(false);
  }

  useEffect(() => {
    if (
      !isComputer ||
      record.result ||
      state.winner ||
      state.turn === human ||
      aiError
    )
      return;
    let cancelled = false;
    const controller = new AbortController();
    setThinking(true);
    const timer = setTimeout(async () => {
      try {
        const decision = await runner.current.choose(strategy, {
          state,
          signal: controller.signal,
          requestId: `${record.moves.length}-${retry}`,
        });
        if (cancelled) return;
        const next = applyAction(state, decision.action);
        setRecord((previous) => ({
          ...previous,
          moves: next.history,
          result: next.winner ? { winner: next.winner, reason: "goal" } : null,
        }));
        setSelection({ ...emptySelection, cursor: next.history.length - 1 });
        playMoveSound(muted, decision.action.kind !== "move");
      } catch (error) {
        if (!cancelled && error.name !== "AbortError")
          setAiError("策略未能应手。请检查本地接口配置，然后重试。");
      } finally {
        if (!cancelled) setThinking(false);
      }
    }, 350);
    return () => {
      cancelled = true;
      clearTimeout(timer);
      controller.abort();
      runner.current.cancel();
    };
  }, [
    isComputer,
    record.moves.join(","),
    Boolean(record.result),
    human,
    strategy,
    searchDifficulty,
    searchEndpoint,
    retry,
  ]);

  const canPrev = branch ? selection.branchCursor >= 0 : selection.cursor >= 0;
  const canNext = branch
    ? selection.branchCursor < branch.moves.length - 1
    : selection.cursor < record.moves.length - 1;
  const goFirst = useCallback(() => {
    setPlaying(false);
    setSelection(emptySelection);
  }, []);
  function goLast() {
    setPlaying(false);
    setSelection({ ...emptySelection, cursor: record.moves.length - 1 });
  }
  function step(direction) {
    setPlaying(false);
    if (branch && direction < 0 && selection.branchCursor <= 0) {
      selectMain(branch.anchor);
    } else if (branch)
      selectBranch(
        selection.branchId,
        Math.max(
          0,
          Math.min(branch.moves.length - 1, selection.branchCursor + direction),
        ),
      );
    else
      selectMain(
        Math.max(
          -1,
          Math.min(record.moves.length - 1, selection.cursor + direction),
        ),
      );
  }
  function togglePlay() {
    if (!canNext)
      setSelection(
        branch ? { ...selection, branchCursor: -1 } : emptySelection,
      );
    setPlaying((value) => !value);
  }
  useEffect(() => {
    if (!playing) return;
    const timer = setInterval(() => {
      setSelection((previous) => {
        const line =
          previous.branchId === null
            ? null
            : record.variations[previous.branchId];
        const atEnd = line
          ? previous.branchCursor >= line.moves.length - 1
          : previous.cursor >= record.moves.length - 1;
        if (atEnd) {
          setPlaying(false);
          return previous;
        }
        const next = line
          ? { ...previous, branchCursor: previous.branchCursor + 1 }
          : { ...previous, cursor: previous.cursor + 1 };
        const reachesEnd = line
          ? next.branchCursor === line.moves.length - 1
          : next.cursor === record.moves.length - 1;
        if (reachesEnd) setPlaying(false);
        return next;
      });
    }, 1000 / speed);
    return () => clearInterval(timer);
  }, [playing, speed, record.moves.length, record.variations]);
  useEffect(() => {
    if (!isReplay || modal) return;
    function keyboard(event) {
      if (
        event.target.closest("input,textarea,select") ||
        (event.target.closest("button") && [" ", "Enter"].includes(event.key))
      )
        return;
      if (
        (event.ctrlKey || event.metaKey) &&
        event.key.toLowerCase() === "c" &&
        !getSelection()?.toString()
      ) {
        event.preventDefault();
        copyText(record.moves.join(","));
        return;
      }
      const actions = {
        ArrowLeft: () => step(-1),
        ArrowRight: () => step(1),
        ArrowUp: goFirst,
        ArrowDown: goLast,
        " ": togglePlay,
        End: togglePlay,
      };
      if (actions[event.key]) {
        event.preventDefault();
        actions[event.key]();
      }
    }
    addEventListener("keydown", keyboard);
    return () => removeEventListener("keydown", keyboard);
  });
  async function copyText(text) {
    try {
      await navigator.clipboard.writeText(text);
      notify("已复制");
    } catch {
      setModal({ type: "copy", text });
    }
  }
  function saveRecord() {
    setMenu(false);
    const url = URL.createObjectURL(
      new Blob([exportRecord(record)], { type: "application/json" }),
    );
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = "quoridor-lab-game.json";
    anchor.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }
  async function analyze(id) {
    setSuggestion({ loading: true });
    setModal(null);
    try {
      const result = await analysisRunner.current.choose(id, {
        state,
        requestId: displayedMoves.join(","),
      });
      setSuggestion({ move: result.notation, source: strategyNames[id] });
    } catch (error) {
      if (error.name !== "AbortError")
        setSuggestion({
          error: "分析策略尚未配置或响应失败，请检查本地服务。",
        });
    }
  }
  useEffect(() => {
    analysisRunner.current.cancel();
    setSuggestion(null);
  }, [displayedMoves.join(","), path]);
  function startDrag(kind, event) {
    if (locked) return;
    dragCleanup.current?.();
    const pointerId = event.pointerId;
    const source = event.currentTarget;
    try {
      source.setPointerCapture(pointerId);
    } catch {
      /* Pointer may have already ended. */
    }
    const start = { x: event.clientX, y: event.clientY };
    let active = false;
    const activate = () => {
      active = true;
      setDragKind(kind);
      setDragPosition(start);
    };
    if (event.pointerType === "touch")
      dragTimer.current = setTimeout(activate, 250);
    else activate();
    const move = (pointer) => {
      if (pointer.pointerId !== pointerId) return;
      if (
        !active &&
        Math.hypot(pointer.clientX - start.x, pointer.clientY - start.y) > 8
      )
        clearTimeout(dragTimer.current);
      if (active) {
        pointer.preventDefault();
        setDragPosition({ x: pointer.clientX, y: pointer.clientY });
        const target = document
          .elementsFromPoint(pointer.clientX, pointer.clientY)
          .find(
            (element) => element.dataset.kind === kind && element.dataset.wall,
          );
        setDragTarget(target?.dataset.wall || null);
      }
    };
    const end = (pointer) => {
      if (pointer.pointerId !== pointerId) return;
      clearTimeout(dragTimer.current);
      if (active && pointer.type !== "pointercancel") {
        const slot = document
          .elementsFromPoint(pointer.clientX, pointer.clientY)
          .find(
            (element) => element.dataset.kind === kind && element.dataset.wall,
          );
        if (slot)
          handleAction({ kind, ...parseCoordinates(slot.dataset.wall) });
      }
      setDragKind(null);
      setDragPosition(null);
      setDragTarget(null);
      try {
        if (source.hasPointerCapture(pointerId))
          source.releasePointerCapture(pointerId);
      } catch {
        /* Already released. */
      }
      dragCleanup.current = null;
      document.removeEventListener("pointermove", move);
      document.removeEventListener("pointerup", end);
      document.removeEventListener("pointercancel", end);
    };
    dragCleanup.current = () => {
      clearTimeout(dragTimer.current);
      try {
        if (source.hasPointerCapture(pointerId))
          source.releasePointerCapture(pointerId);
      } catch {
        /* Already released. */
      }
      document.removeEventListener("pointermove", move);
      document.removeEventListener("pointerup", end);
      document.removeEventListener("pointercancel", end);
      setDragKind(null);
      setDragPosition(null);
      setDragTarget(null);
      dragCleanup.current = null;
    };
    document.addEventListener("pointermove", move, { passive: false });
    document.addEventListener("pointerup", end);
    document.addEventListener("pointercancel", end);
  }
  function statusPanel() {
    return (
      <>
        {(thinking || aiError) && (
          <div className="ai-status" role="status">
            {thinking ? (
              t("思考中…")
            ) : (
              <>
                <p>{t(aiError)}</p>
                <button
                  onClick={() => {
                    setAiError("");
                    setRetry((value) => value + 1);
                  }}
                >
                  {t("重试")}
                </button>
                <button onClick={newGame}>{t("重新开始")}</button>
              </>
            )}
          </div>
        )}
        {suggestion && (
          <div className="suggestion" role="status">
            {suggestion.loading
              ? t("分析中…")
              : (suggestion.error && t(suggestion.error)) || (
                  <>
                    <span>
                      {t("{strategy}建议", { strategy: t(suggestion.source) })}
                    </span>
                    <button
                      onClick={() =>
                        handleAction({
                          kind:
                            suggestion.move.length === 2
                              ? "move"
                              : suggestion.move[0],
                          ...parseCoordinates(suggestion.move),
                        })
                      }
                    >
                      {suggestion.move}
                    </button>
                  </>
                )}
          </div>
        )}
      </>
    );
  }
  function rackControls(mobile = false) {
    if (!rack && !mobile) return null;
    return (
      <div className="wall-rack">
        {!mobile && (
          <button
            className="rack-title"
            aria-expanded={rackExpanded}
            onClick={() => setRackExpanded(!rackExpanded)}
          >
            {t("拖放路障")}{" "}
            <ChevronDownIcon
              className={
                rackExpanded ? "rack-chevron expanded" : "rack-chevron"
              }
            />
          </button>
        )}
        {(mobile || rackExpanded) && (
          <div className="rack-pieces">
            {["h", "v"].map((kind) => (
              <button
                key={kind}
                className={`rack-piece rack-${kind} player-${state.turn}`}
                aria-label={kind === "h" ? t("拖放横墙") : t("拖放竖墙")}
                disabled={locked || state.remaining[state.turn - 1] === 0}
                onPointerDown={(event) => startDrag(kind, event)}
              >
                <span className={mobile ? "rack-chip" : "rack-plain"}>
                  <i />
                  {mobile && (
                    <span>{kind === "h" ? t("横向") : t("纵向")}</span>
                  )}
                </span>
              </button>
            ))}
          </div>
        )}
      </div>
    );
  }
  function optionsMenu() {
    return (
      menu && (
        <>
          <button
            className="menu-dismiss"
            aria-label={t("关闭菜单")}
            onClick={() => setMenu(false)}
          />
          <div className="options-menu">
            <LanguageSelector />
            <button
              onClick={() => {
                setRack(!rack);
                setMenu(false);
              }}
            >
              {rack && <CheckIcon />}
              {t("拖放路障")}
            </button>
            <button
              onClick={() => {
                setLight(!light);
                setMenu(false);
              }}
            >
              {light ? t("切换到深色棋盘") : t("切换到浅色棋盘")}
            </button>
            <button
              onClick={() => {
                setModal("records");
                setMenu(false);
              }}
            >
              {t("本地对局记录")}
            </button>
            {!isReplay && (
              <button onClick={saveRecord}>{t("导出棋谱 JSON")}</button>
            )}
            {isReplay && (
              <>
                <button
                  onClick={() => {
                    setMenu(false);
                    copyText(shareUrl(encodeShare(record)));
                  }}
                >
                  {t("分享回放")}
                </button>
                <button
                  onClick={() => {
                    setMenu(false);
                    setFlipped(!flipped);
                  }}
                >
                  {t("旋转棋盘")}
                </button>
                <button
                  onClick={() => {
                    setModal("import");
                    setMenu(false);
                  }}
                >
                  {t("载入棋谱")}
                </button>
                <button onClick={saveRecord}>{t("保存棋谱")}</button>
              </>
            )}
          </div>
        </>
      )
    );
  }
  function replayControls(mobile = false) {
    return (
      <div className="replay-controls">
        {(sampleCollection || !record.moves.length) && (
          <select
            className="sample-game-select"
            aria-label={t("选择抽样棋谱")}
            value={sampleCollection ? `${sampleCollection.key}=${query.get(sampleCollection.key)}` : ""}
            onChange={(event) => navigate(`/analysis?${event.target.value}&ply=0`)}
          >
            <option value="" disabled>{t("选择抽样棋谱")}</option>
            {replaySamples.map(({ key, label, games }) => (
              <optgroup key={key} label={t(label)}>
                {games.map((sample, index) => (
                  <option key={sample.id} value={`${key}=${index + 1}`}>
                    {t("{collection} · 第 {number} / {count} 局", {
                      collection: t(label), number: index + 1, count: games.length,
                    })}
                  </option>
                ))}
              </optgroup>
            ))}
          </select>
        )}
        <div className="playback-buttons">
          <IconButton
            icon={BackwardIcon}
            label={t("首步")}
            onClick={goFirst}
            disabled={selection.cursor < 0 && !branch}
          />
          <IconButton
            icon={ChevronLeftIcon}
            label={t("上一步")}
            onClick={() => step(-1)}
            disabled={!canPrev}
          />
          <IconButton
            icon={playing ? PauseSolidIcon : PlaySolidIcon}
            label={playing ? t("暂停") : t("播放")}
            onClick={togglePlay}
            disabled={!record.moves.length && !branch}
          />
          <IconButton
            icon={ChevronRightIcon}
            label={t("下一步")}
            onClick={() => step(1)}
            disabled={!canNext}
          />
          <IconButton
            icon={ForwardIcon}
            label={t("末步")}
            onClick={goLast}
            disabled={selection.cursor === record.moves.length - 1 && !branch}
          />
          <select
            aria-label={t("回放速度")}
            value={speed}
            onChange={(event) => setSpeed(Number(event.target.value))}
          >
            {[0.5, 1, 2, 3, 5].map((value) => (
              <option key={value} value={value}>
                {value}×
              </option>
            ))}
          </select>
        </div>
        <div className="analysis-actions">
          <button onClick={() => setModal("analyze")}>
            <AnalysisIcon />
            {t("分析对局")}
          </button>
          <IconButton
            icon={ArrowDownTrayIcon}
            label={t("下载片段")}
            onClick={() => setModal("clip")}
          />
          {mobile ? (
            <div className="menu-anchor mobile-replay-options">
              <IconButton
                icon={EllipsisHorizontalIcon}
                label={t("更多")}
                onClick={() => setMenu(!menu)}
              />
              {optionsMenu()}
            </div>
          ) : (
            <>
              <IconButton
                icon={LinkIcon}
                label={t("分享回放")}
                onClick={() => copyText(shareUrl(encodeShare(record)))}
              />
              <IconButton
                icon={ArrowsUpDownIcon}
                label={t("旋转棋盘")}
                onClick={() => setFlipped(!flipped)}
              />
            </>
          )}
        </div>
      </div>
    );
  }

  return (
    <>
      {(isReplay || (!isGame && !computerRoute)) && (
        <Sidebar path={path} navigate={navigate} />
      )}
      {isReplay && <MobileReplayHeader navigate={navigate} />}
      {path === "/" ? (
        <div className="with-sidebar">
          <Lobby navigate={navigate} />
        </div>
      ) : path === "/training" ? (
        <TrainingDashboard navigate={navigate} />
      ) : path === "/arena" ? (
        <ArenaLeaderboard navigate={navigate} />
      ) : isGame ? (
        <main
          className={`game-stage ${isReplay ? "with-sidebar replay-stage" : ""}`}
        >
          <div className="game-layout" ref={gameLayoutRef}>
            <div className="mobile-toolbar">
              <IconButton
                icon={ChevronLeftIcon}
                label={t("回到大厅")}
                onClick={() => navigate("/")}
              />
              {!isReplay && (
                <>
                  <button
                    onClick={resign}
                    disabled={locked}
                    className={`mobile-resign ${confirmResign ? "danger" : ""}`}
                  >
                    <FlagIcon />
                    {confirmResign ? t("确定？") : t("认输")}
                  </button>
                  {!isComputer && (
                    <IconButton
                      icon={ArrowUturnLeftIcon}
                      label={t("悔棋")}
                      disabled={!record.moves.length || finished}
                      onClick={undo}
                    />
                  )}
                </>
              )}
              <button
                className="mobile-move-summary"
                onClick={() => setModal("moves")}
              >
                {record.moves.length
                  ? `${Math.ceil(record.moves.length / 2)}. ${record.moves.slice(-2).join(" ")}`
                  : t("还没有走棋")}
              </button>
              <div className="menu-anchor">
                <IconButton
                  icon={EllipsisHorizontalIcon}
                  label={t("更多")}
                  onClick={() => setMenu(!menu)}
                />
                {optionsMenu()}
              </div>
            </div>
            <div className="mobile-top-card">
              <PlayerCard
                player={topPlayer}
                state={state}
                name={names[topPlayer]}
                highlighted={state.turn === topPlayer && !finished}
              />
            </div>
            {isReplay && (
              <div className="mobile-replay-cards">
                {[1, 2].map((player) => (
                  <PlayerCard
                    key={player}
                    player={player}
                    state={state}
                    name={replayName(player)}
                    highlighted={state.turn === player}
                  />
                ))}
              </div>
            )}
            <Board
              state={state}
              onAction={handleAction}
              disabled={!isReplay && locked}
              flipped={flipped}
              light={light}
              analysis={isReplay}
              dragKind={dragKind}
              dragTarget={dragTarget}
            >
              {finished && (
                <ResultCard
                  title={
                    isComputer
                      ? record.result.winner === human
                        ? t("你赢了")
                        : t("你输了")
                      : t("玩家 {player} 获胜！", {
                          player: record.result.winner,
                        })
                  }
                  description={
                    record.result.reason === "resign"
                      ? t("{player}认输了", {
                          player: names[3 - record.result.winner],
                        })
                      : t("{player}先抵达终点", {
                          player: names[record.result.winner],
                        })
                  }
                  onNewGame={newGame}
                  onHome={() => navigate("/")}
                  onAnalyze={() => navigate(encodeShare(record))}
                  onSave={saveRecord}
                />
              )}
            </Board>
            {isReplay && (
              <section
                className="mobile-replay-panel"
                aria-label={t("回放面板")}
              >
                {replayControls(true)}
                <MoveList
                  record={record}
                  selection={selection}
                  onMain={selectMain}
                  onBranch={selectBranch}
                  onDeleteBranch={deleteBranch}
                  replaying
                />
              </section>
            )}
            <div className="mobile-bottom-card">
              <PlayerCard
                player={bottomPlayer}
                state={state}
                name={names[bottomPlayer]}
                highlighted={state.turn === bottomPlayer && !finished}
              />
            </div>
            <div className="mobile-rack">
              {statusPanel()}
              {rackControls(true)}
              {isReplay && replayControls()}
            </div>
            <section
              className="game-panel"
              aria-label={isReplay ? t("回放面板") : t("对局面板")}
            >
              <header className="panel-toolbar">
                {!isReplay && (
                  <button
                    className="lobby-button"
                    onClick={() => navigate("/")}
                  >
                    <ArrowLeftIcon />
                    {t("大厅")}
                  </button>
                )}
                {isReplay && <span className="replay-toolbar-spacer" />}
                <IconButton
                  icon={muted ? SpeakerXMarkIcon : SpeakerWaveIcon}
                  label={muted ? t("开启声音") : t("关闭声音")}
                  onClick={() => setMuted(!muted)}
                />
                {!isReplay && (
                  <IconButton
                    icon={ArrowsUpDownIcon}
                    label={t("旋转棋盘")}
                    onClick={() => setFlipped(!flipped)}
                  />
                )}
                <div className="menu-anchor">
                  <IconButton
                    icon={EllipsisHorizontalIcon}
                    label={t("更多")}
                    onClick={() => setMenu(!menu)}
                  />
                  {optionsMenu()}
                </div>
              </header>
              {isReplay ? (
                <div className="replay-player-cards">
                  {[1, 2].map((player) => (
                    <PlayerCard
                      key={player}
                      player={player}
                      state={state}
                    name={replayName(player)}
                      highlighted={state.turn === player}
                    />
                  ))}
                </div>
              ) : (
                <div className="panel-player">
                  <PlayerCard
                    player={topPlayer}
                    state={state}
                    name={names[topPlayer]}
                    highlighted={state.turn === topPlayer && !finished}
                  />
                </div>
              )}
              <MoveList
                record={record}
                selection={
                  isReplay
                    ? selection
                    : { ...emptySelection, cursor: record.moves.length - 1 }
                }
                onMain={isReplay ? selectMain : () => {}}
                onBranch={selectBranch}
                onDeleteBranch={deleteBranch}
                replaying={isReplay}
              />
              {statusPanel()}
              {rackControls()}
              {!isReplay && (
                <div className="panel-player bottom-player">
                  <PlayerCard
                    player={bottomPlayer}
                    state={state}
                    name={names[bottomPlayer]}
                    highlighted={state.turn === bottomPlayer && !finished}
                  />
                </div>
              )}
              {isReplay ? (
                replayControls()
              ) : (
                <footer className="game-actions">
                  {!isComputer && (
                    <button
                      onClick={undo}
                      disabled={!record.moves.length || finished || thinking}
                    >
                      {t("悔棋")}
                    </button>
                  )}
                  <button
                    className={confirmResign ? "danger" : ""}
                    onClick={resign}
                    disabled={locked}
                  >
                    <FlagIcon />
                    {confirmResign ? t("确定？") : t("认输")}
                  </button>
                </footer>
              )}
            </section>
          </div>
        </main>
      ) : computerRoute ? (
        <main className="computer-page">
          <header>
            <a
              className="brand"
              href="/"
              onClick={(event) => {
                event.preventDefault();
                navigate("/");
              }}
            >
              <img src="/source-assets/favicon.svg" alt="" />
              Quoridor Lab
            </a>
            <div className="computer-header-actions">
              <LanguageSelector />
              <button onClick={() => navigate("/")}>
                <HomeIcon />
                {t("首页")}
              </button>
            </div>
          </header>
          <section className="computer-card">
            <h1>{t("与电脑对战")}</h1>
            <label className="field-label">{t("执子")}</label>
            <div className="side-options">
              {[1, 2].map((player) => (
                <button
                  key={player}
                  className={human === player ? "selected-option" : ""}
                  onClick={() => setHuman(player)}
                >
                  <span className={`player-dot player-${player}`} />
                  {player === 1 ? t("红方") : t("蓝方")}
                </button>
              ))}
            </div>
            <p className="muted">{human === 1 ? t("你先走") : t("电脑先走")}</p>
            <label className="field-label" htmlFor="strategy">
              {t("本地策略接口")}
            </label>
            <select
              id="strategy"
              value={strategy}
              onChange={(event) => setStrategy(event.target.value)}
            >
              {Object.entries(strategyNames).map(([id, name]) => (
                <option key={id} value={id}>
                  {t(name)}
                </option>
              ))}
            </select>
            {strategy === "search" && (
              <div className="search-difficulty">
                <span className="field-label" id="search-difficulty-label">
                  {t("搜索难度")}
                </span>
                <div
                  className="difficulty-options search-difficulty-options"
                  role="group"
                  aria-labelledby="search-difficulty-label"
                >
                  {Object.entries(SEARCH_DIFFICULTIES).map(([level, label]) => (
                    <button
                      key={level}
                      type="button"
                      className={
                        searchDifficulty === level ? "selected-option" : ""
                      }
                      aria-pressed={searchDifficulty === level}
                      onClick={() => setSearchDifficulty(level)}
                    >
                      {t(label)}
                    </button>
                  ))}
                </div>
                <p className="integration-note">
                  {t(
                    {
                      easy: "适合熟悉规则，电脑偶尔会随机落子。",
                      medium: "默认难度，适合日常练习。",
                      hard: "电脑会思考更久，每步约需 2 秒。",
                    }[searchDifficulty],
                  )}
                </p>
              </div>
            )}
            {remoteStrategies.includes(strategy) && (
              <label className="field-label">
                {t("策略服务地址")}
                <input
                  aria-label={t("策略服务地址")}
                  value={strategy === "search"
                    ? searchEndpoint
                    : endpoints[strategy] || ""}
                  onChange={(event) =>
                    setEndpoints({
                      ...endpoints,
                      [strategy === "search"
                        ? `search_${searchDifficulty}`
                        : strategy]: event.target.value,
                    })
                  }
                  placeholder={defaultEndpoints[strategy]}
                />
              </label>
            )}
            {!remoteStrategies.includes(strategy) && strategy !== selectedRun && (
              <p className="integration-note">
                {t("最短路和随机策略是基线。")}
              </p>
            )}
            <button
              className="primary full-width"
              onClick={() => {
                if (remoteStrategies.includes(strategy)) {
                  const url = strategy === "search"
                    ? searchEndpoint
                    : endpoints[strategy]?.trim() || defaultEndpoints[strategy];
                  if (!url) {
                    notify("请填写策略服务地址。");
                    return;
                  }
                  agentRegistry.register(
                    strategy,
                    httpAgent(url),
                  );
                  writePreference("agentEndpoints", endpoints);
                }
                newGame();
                setComputerStarted(true);
              }}
            >
              {t("开始对局")}
            </button>
          </section>
        </main>
      ) : (
        <main className="content-page with-sidebar">
          {path === "/rules" ? (
            <>
              <h1>{t("玩法")}</h1>
              <section className="text-card">
                <h2>{t("双人经典模式")}</h2>
                <p>
                  {t(
                    "在 9×9 棋盘上，红方从 e1 出发，蓝方从 e9 出发。红方先行，率先到达对面任意一格的玩家获胜。",
                  )}
                </p>
                <h3>{t("移动棋子")}</h3>
                <p>
                  {t(
                    "每回合可以上下左右移动一格。与对方相邻且身后畅通时，可以直接跳过对方。对方身后有墙或位于边界时，可以从两侧斜跳。",
                  )}
                </p>
                <h3>{t("放置路障")}</h3>
                <p>
                  {t(
                    "每人拥有 10 道长两格的路障。每回合选择移动或放墙，路障对双方生效。路障不能重叠或交叉，必须为双方各保留至少一条到终点的路径。两道墙首尾相接的接缝允许另一道墙穿过。",
                  )}
                </p>
                <button className="primary" onClick={() => navigate("/local")}>
                  {t("开始本地对战")}
                </button>
              </section>
            </>
          ) : path === "/settings" ? (
            <>
              <h1>{t("设置")}</h1>
              <section className="text-card settings-card">
                <LanguageSelector showLabel />
                <label>
                  {t("声音")}
                  <input
                    type="checkbox"
                    checked={!muted}
                    onChange={(event) => setMuted(!event.target.checked)}
                  />
                </label>
                <label>
                  {t("浅色棋盘")}
                  <input
                    type="checkbox"
                    checked={light}
                    onChange={(event) => setLight(event.target.checked)}
                  />
                </label>
                <label>
                  {t("拖放路障")}
                  <input
                    type="checkbox"
                    checked={rack}
                    onChange={(event) => setRack(event.target.checked)}
                  />
                </label>
                <h2>{t("AI 接口")}</h2>
                <p>
                  {t(
                    "支持浏览器策略、Web Worker 和本地 HTTP 服务。MLP、CNN 与搜索型 AI 共用 209 个动作编号和合法动作掩码。",
                  )}
                </p>
                <button
                  className="secondary"
                  onClick={() => navigate("/computer")}
                >
                  {t("选择本地策略")}
                </button>
              </section>
            </>
          ) : (
            <>
              <h1>{t("页面未找到")}</h1>
              <section className="text-card">
                <p>{t("请从首页选择本地对战或人机对战。")}</p>
                <button className="primary" onClick={() => navigate("/local")}>
                  {t("本地对战")}
                </button>
                <button className="secondary" onClick={() => navigate("/")}>
                  {t("回到大厅")}
                </button>
              </section>
            </>
          )}
        </main>
      )}
      {notice && (
        <div className="toast" role="status">
          {t(notice)}
        </div>
      )}
      {dragPosition && (
        <div
          className={`drag-ghost ghost-${dragKind} player-${state.turn}`}
          style={{ left: dragPosition.x, top: dragPosition.y }}
        />
      )}
      {modal === "clip" && (
        <ClipDialog
          record={record}
          flipped={flipped}
          onClose={() => setModal(null)}
        />
      )}
      {modal === "records" && (
        <Modal title={t("本地对局记录")} onClose={() => setModal(null)} wide>
          <p className="muted">
            {t(
              "对局有行动后自动保存于此设备。刷新本地对战会开启新棋局，可在这里恢复记录。",
            )}
          </p>
          {!savedRecords.length && <p>{t("暂无保存的对局。")}</p>}
          <div className="saved-record-list">
            {savedRecords.map((entry) => (
              <div className="saved-record" key={entry.id}>
                <div>
                  <strong>
                    {entry.mode === "computer"
                      ? t("人机 · {strategy}", {
                          strategy: strategyLabel(
                            entry.strategy,
                            savedSearchDifficulty(entry),
                          ),
                        })
                      : t("本地双人")}
                  </strong>
                  <p className="muted">
                    {new Date(entry.updatedAt).toLocaleString(locale)} ·{" "}
                    {t("{count} 步", { count: entry.record.moves.length })} ·{" "}
                    {entry.record.result ? t("已结束") : t("进行中")}
                  </p>
                </div>
                <div>
                  <button onClick={() => restoreRecord(entry)}>
                    {t("恢复")}
                  </button>{" "}
                  <button onClick={() => navigate(encodeShare(entry.record))}>
                    {t("回放")}
                  </button>{" "}
                  <button onClick={() => deleteSaved(entry.id)}>
                    {t("删除")}
                  </button>
                </div>
              </div>
            ))}
          </div>
        </Modal>
      )}
      {modal === "import" && (
        <Modal title={t("载入棋谱")} onClose={() => setModal(null)}>
          <ImportForm onImport={(next) => navigate(encodeShare(next))} />
        </Modal>
      )}
      {modal === "moves" && (
        <Modal title={t("棋谱")} onClose={() => setModal(null)}>
          <MoveList
            record={record}
            selection={selection}
            onMain={(index) => {
              if (isReplay) selectMain(index);
              setModal(null);
            }}
            onBranch={selectBranch}
            onDeleteBranch={deleteBranch}
            replaying
          />
        </Modal>
      )}
      {modal === "analyze" && (
        <Modal title={t("分析对局")} onClose={() => setModal(null)}>
          <p className="muted">{t("选择已接入的策略分析当前局面。")}</p>
          <div className="analysis-strategies">
            {Object.entries(strategyNames)
              .filter(([id]) => id !== "random")
              .map(([id, name]) => (
                <button
                  className="secondary"
                  key={id}
                  onClick={() => analyze(id)}
                >
                  {t(name)}
                </button>
              ))}
          </div>
          <p className="integration-note">
            {t("MLP 和 CNN 通过本地模型服务分析局面。")}
          </p>
        </Modal>
      )}
      {modal?.type === "copy" && (
        <Modal title={t("复制内容")} onClose={() => setModal(null)}>
          <textarea
            readOnly
            value={modal.text}
            rows={5}
            onFocus={(event) => event.target.select()}
          />
        </Modal>
      )}
    </>
  );
}

function parseCoordinates(move) {
  const square = move.length === 2 ? move : move.slice(1);
  return {
    row: (move.length === 2 ? 9 : 8) - Number(square[1]),
    col: square.charCodeAt(0) - 97,
  };
}
