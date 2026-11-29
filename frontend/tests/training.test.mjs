import test from 'node:test';
import assert from 'node:assert/strict';
import { createRecord, decodeShare, replaySelection } from '../src/game/record.js';
import { arenaEntries, arenaIsRunning, arenaStandings, fixedOpponentRows, selfplayStandings } from '../src/game/arena.js';
import { chooseTrainingRun, courseStageRuns, trainingBatchProgress, trainingReplayUrl, validatePrediction } from '../src/game/training.js';
import { translate } from '../src/translations.js';

test('fixed opponents use the benchmark reference and show scores before and after settlement', () => {
  const t = key => key;
  const course = { wall_full_arena: { status: 'completed', selfplay_round: 35,
    ratings: [['mlp-level1', 1450], ['bfs', 1500], ['level3', 2000]] } };
  assert.deepEqual(fixedOpponentRows(course, t).map(row => row.elo), [2000, 1450]);
  const score = { wins: 10, losses: 22, truncated: 0 };
  course.az_benchmark = { reference_ratings: { level3: 2050 }, history: [
    { round: 50, models: { mlp: { opponents: { level3: score } }, cnn32: { opponents: { level3: score } } } },
  ] };
  assert.deepEqual(fixedOpponentRows(course, t), [
    { id: 'level3', name: '搜索型 AI · 困难', elo: 2050, mlp: score, cnn32: score },
  ]);
  delete course.az_benchmark.reference_ratings;
  course.wall_full_arena.selfplay_round = 100;
  assert.equal(fixedOpponentRows(course, t)[0].elo, undefined);
});

test('the active run is preferred without overriding an explicit history selection', () => {
  const runs = [{ id: 'old', status: 'completed' }, { id: 'current', status: 'training' }];
  assert.equal(chooseTrainingRun(runs, ''), 'current');
  assert.equal(chooseTrainingRun(runs, 'old'), 'current');
  assert.equal(chooseTrainingRun(runs, 'old', true), 'old');
  assert.equal(chooseTrainingRun([], 'old'), '');
});

test('a pending course level links to its active independent run', () => {
  const stage = { level: 3, runs: { mlp: 'scheduled-mlp', cnn32: 'scheduled-cnn32' } };
  const mlp = { id: 'independent-mlp', kind: 'phase1', phase1_level: 3, architecture: 'mlp',
    status: 'training', checkpoint_saved: true };
  const older = { ...mlp, id: 'paused-mlp', status: 'stopped' };
  const wrongLevel = { ...mlp, id: 'level2-cnn32', architecture: 'cnn32', phase1_level: 2 };
  let selections = courseStageRuns(stage, [wrongLevel, older, mlp]);
  assert.deepEqual(selections.map(({ id, independent }) => [id, independent]),
    [['independent-mlp', true], ['scheduled-cnn32', false]]);
  const scheduled = { ...mlp, id: 'scheduled-mlp', status: 'completed' };
  selections = courseStageRuns(stage, [older, mlp, scheduled]);
  assert.equal(selections[0].run, scheduled);
  assert.equal(selections[0].independent, false);
});

test('batch progress shows fractional first-epoch work and caps the final partial batch', () => {
  const progress = trainingBatchProgress({ batch: 97, batches: 25625, batch_size: 256, train_samples: 6559801 });
  assert.equal(progress.processedSamples, 24832);
  assert.ok(progress.percentage > 0.37 && progress.percentage < 0.39);
  assert.equal(trainingBatchProgress({ batch: 4, batches: 3, batch_size: 4, train_samples: 10 }).processedSamples, 10);
  assert.equal(trainingBatchProgress({ batch: 4, batches: 3 }).percentage, 100);
  assert.equal(trainingBatchProgress(null).percentage, 0);
});

test('prediction replay preserves the source game and the displayed branch position', () => {
  const original = ['e2', 'e8', 'e3'];
  const url = trainingReplayUrl(original, 1, { predicted_moves: ['d9', 'e3'] }, 1);
  const search = new URL(url, 'http://localhost').search;
  const record = decodeShare(search);
  assert.deepEqual(record.moves, original);
  assert.deepEqual(record.variations, [{ anchor: 0, moves: ['d9', 'e3'] }]);
  assert.deepEqual(replaySelection(record, search), { cursor: 0, branchId: 0, branchCursor: 0 });
  const opening = new URL(trainingReplayUrl(original, 0, { predicted_moves: ['d1'] }), 'http://localhost');
  assert.deepEqual(replaySelection(decodeShare(opening.search), opening.search),
    { cursor: -1, branchId: 0, branchCursor: -1 });
});

test('source replay links open at the chosen ply and old links keep their defaults', () => {
  const record = createRecord(['e2', 'e8'], null, [{ anchor: 0, moves: ['d9'] }]);
  assert.deepEqual(replaySelection(record), { cursor: 1, branchId: 0, branchCursor: 0 });
  const search = new URL(trainingReplayUrl(record.moves, 1), 'http://localhost').search;
  assert.deepEqual(replaySelection(decodeShare(search), search), { cursor: 0, branchId: null, branchCursor: -1 });
  assert.equal(replaySelection(record, '?ply=999&branch=999').cursor, 1);
});

test('stale checkpoint, mismatched position and illegal predictions are rejected', () => {
  const input = { runId: 'cnn', revision: 'v1', moves: ['e2'] };
  const result = { run_id: 'cnn', revision: 'v1', moves: ['e2'],
    top_actions: [{ notation: 'e8', probability: 0.4 }], predicted_moves: ['e8', 'e3'] };
  assert.equal(validatePrediction(result, input), result);
  assert.throws(() => validatePrediction({ ...result, revision: 'v0' }, input));
  assert.throws(() => validatePrediction({ ...result, moves: [] }, input));
  assert.throws(() => validatePrediction({ ...result, predicted_moves: ['e7'] }, input));
  assert.throws(() => validatePrediction({ ...result, top_actions: [{ notation: 'e8', probability: NaN }] }, input));
});

test('self-play Elo follows completed round numbers and keeps explicit history pinned', () => {
  const t = (key, values) => translate('zh-CN', key, values);
  const mlp = { architecture: 'mlp', mode: 'guarded', elo: 1685.65, delta_elo: 4.19,
    opportunities: 435, misses: 0, truncated: 0, promoted: false };
  const cnn = { ...mlp, architecture: 'cnn32', elo: 1763.88, delta_elo: -34.44, opportunities: 639 };
  const latest = { round: 35, games: 3200, entries: [mlp, cnn] };
  const historical = { round: 1, games: 4400, entries: [mlp, { ...mlp, mode: 'direct' }] };
  const course = { wall_full_arena: { ratings: [['bfs', 1500]] }, selfplay_rounds: [latest, historical] };
  assert.deepEqual(selfplayStandings(course, null, t).entries.map(row => [row.name, row.delta_elo]),
    [['MLP 第 35 轮', 4.19], ['CNN 第 35 轮', -34.44]]);
  const next = { ...course, selfplay_rounds: [{ ...latest, round: 36 }, latest, historical] };
  assert.equal(selfplayStandings(next, null, t).round.round, 36);
  assert.equal(selfplayStandings(next, 35, t).round.round, 35);
  assert.deepEqual(selfplayStandings(next, 1, t).entries.map(row => [row.id, row.modeName]),
    [['1-mlp-guarded', '新版下墙 MCTS'], ['1-mlp-direct', '直接选招']]);
  assert.deepEqual(arenaEntries(arenaStandings(next), t).map(row => row.id), ['bfs']);
});

test('Arena keeps polling during self-play even after the full Arena has finished', () => {
  const completed = { wall_full_arena: { status: 'completed' } };
  assert.equal(arenaIsRunning({ ...completed, phase3_loop: { status: 'running' } }), true);
  assert.equal(arenaIsRunning({ ...completed, phase3: { status: 'evaluating' } }), true);
  assert.equal(arenaIsRunning({ ...completed, phase3_loop: { status: 'paused' } }), false);
});

test('full Arena displays official round entrants and keeps published match totals while rerunning', () => {
  const t = (key, values) => translate('zh-CN', key, values);
  const priorRating = [['cnn32-wall-global-route', 2200], ['bfs', 1500]];
  const priorModel = { name: 'cnn32-wall-global-route', arch: 'cnn32', mode: 'global-route' };
  const pending = arenaStandings({ wall_full_arena: {
    status: 'running', ratings: priorRating, models: [priorModel], games: 60000,
    selfplay_round: 35, published_pairs: 300, completed_pairs: 20, pairs: 351,
  } });
  assert.equal(pending.pairs, 300);
  assert.equal(pending.progress.pairs, 351);
  assert.equal(pending.progress.selfplay_round, 35);
  assert.deepEqual(arenaEntries(pending, t).map(row => row.id), priorRating.map(([id]) => id));

  const cnn = { name: 'cnn32-selfplay-round-35', arch: 'cnn32', mode: 'guarded', selfplay_round: 35 };
  const mlp = { name: 'mlp-selfplay-round-35', arch: 'mlp', mode: 'guarded', selfplay_round: 35 };
  const complete = arenaStandings({ wall_full_arena: {
    status: 'completed', selfplay_round: 35, games: 70200, pairs: 351,
    ratings: [[priorModel.name, 2200], [cnn.name, 1800], [mlp.name, 1725], ['bfs', 1500]],
    models: [priorModel, cnn, mlp],
  } });
  assert.equal(complete.progress, null);
  assert.equal(complete.pairs, 351);
  assert.deepEqual(arenaEntries(complete, t).map(({ rank, name, mode, group }) => [rank, name, mode, group]), [
    [1, 'CNN · 挡墙专项', '全局 MCTS · 墙位复核', 'cnn32'],
    [2, 'CNN 第 35 轮', '新版下墙 MCTS', 'cnn32'],
    [3, 'MLP 第 35 轮', '新版下墙 MCTS', 'mlp'],
    [4, 'BFS 最短路', '', 'baseline'],
  ]);
});

test('the 23-strategy Arena takes priority only after the round robin is complete', () => {
  const t = (key, values) => translate('zh-CN', key, values);
  const old = { wall_full_arena: { status: 'completed', ratings: [['bfs', 1500]] } };
  const pending = { ...old, selected_full_arena: { status: 'running', completed_pairs: 40, pairs: 253 } };
  assert.equal(arenaIsRunning(pending), true);
  assert.deepEqual(arenaStandings(pending).ratings, old.wall_full_arena.ratings);
  assert.equal(arenaStandings(pending).progress.completed_pairs, 40);
  const models = [
    { name: 'cnn32-mcts-256', arch: 'cnn32', label: 'MCTS CNN Level 5', mode: 'global-256', simulations: 256 },
    { name: 'level3', arch: 'baseline', label: '搜索型 AI · 困难', mode: 'search', search_depth: 3 },
    { name: 'mlp-selfplay-round-1650', arch: 'mlp', label: '第 1650 轮 MLP', mode: 'az-repetition',
      selfplay_round: 1650, simulations: 64 },
  ];
  const archive = { ...old, selected_full_arena: { status: 'completed', round: '23 策略循环赛',
    games: 50600, games_per_pair: 200, pairs: 253, models, ratings: models.map(({ name }, index) => [name, 2300 - index]) } };
  const standings = arenaStandings(archive);
  assert.equal(standings.games, 50600);
  assert.equal(standings.progress, null);
  assert.deepEqual(arenaEntries(standings, t).map(({ name, mode, group }) => [name, mode, group]), [
    ['MCTS CNN Level 5', '全局 MCTS · 每手 256 次模拟', 'cnn32'],
    ['搜索型 AI · 困难', '3 层搜索 · Minimax', 'baseline'],
    ['第 1650 轮 MLP', 'AlphaZero · 防重复搜索 · 每手 64 次模拟', 'mlp'],
  ]);
});
