/* Deliberately illustrative data, never presented as an actual experiment. */
(function (root) {
  'use strict';
  function makeDemo() {
    const config = { seed: 42, num_clients: 6, rounds: 30, policy: 'adaptive', k: 2,
      num_collaborators: 1, partition: 'label_skew', labels_per_client: 4, local_steps: 2,
      batch_size: 16, train_per_client: 64, validation_per_client: 16, test_samples: 64,
      hidden_size: 16, learning_rate: 0.05, similarity_metric: 'sum_tensor_l2',
      aggregation_rule: 'uniform_self_and_peers', adaptive_history_window: 10,
      adaptive_loss_window: 6, adaptive_warmup_rounds: 10, adaptive_patience: 3,
      adaptive_entropy_threshold: 0.5, adaptive_min_relative_improvement: 0.01,
      adaptive_exploration_probability: 0.5, adaptive_exploration_rounds: 3, adaptive_cooldown_rounds: 5 };
    const files = { 'config.toml': Object.entries(config).map(([k, v]) => `${k} = ${JSON.stringify(v)}`).join('\n') };
    const selections = [], evaluations = [], controller = [], aggregation = [];
    for (let round = -1; round < config.rounds; round++) {
      for (let client = 0; client < config.num_clients; client++) {
        const offset = client * 0.012;
        evaluations.push({ round, client, validation_loss: 2.2 * Math.exp(-(round + 1) / 22) + 0.22 + offset,
          test_loss: 2.1 * Math.exp(-(round + 1) / 24) + 0.3 + offset,
          test_accuracy: Math.min(0.9, 0.11 + 0.75 * (1 - Math.exp(-(round + 1) / 17)) + offset) });
        if (round < 0) continue;
        const start = 12 + client % 3;
        const exploring = round >= start && round < start + 3;
        const state = exploring ? 'exploring' : round >= start + 3 && round < start + 8 ? 'cooldown' : 'normal';
        const outside = exploring && (round + client) % 2 === 0;
        const peer = (client + (outside ? 3 : 1)) % config.num_clients;
        selections.push({ round, client, selected_peer: peer, selection_branch: outside ? 'exploration' : 'top_k',
          entropy: Math.min(0.8, 0.12 + (round > start ? 0.38 : 0) + client * 0.025),
          repetition_rate: round > start ? 0.5 : 0.9, unique_peers: round > start ? 3 : 1 });
        controller.push({ round, client, state_for_selection: state, effective_exploration_probability: exploring ? 0.5 : 0,
          transitions: round === start ? [{ to_state: 'exploring' }] : [],
          selected_peer: peer, selection_branch: outside ? 'exploration' : 'top_k' });
        aggregation.push({ round, client, aggregation_benefit: 0.015 * Math.sin(round + client) });
      }
    }
    for (const [key, rows] of Object.entries({ selections, evaluations, controller, aggregation })) files[`${key}.jsonl`] = rows.map(r => JSON.stringify(r)).join('\n');
    const run = root.PeerShiftData.parseRun(files, 'Illustrative adaptive run');
    run.demo = true;
    return run;
  }
  root.PeerShiftDemo = { makeDemo };
  if (typeof module !== 'undefined' && module.exports) module.exports = { makeDemo };
})(globalThis);
