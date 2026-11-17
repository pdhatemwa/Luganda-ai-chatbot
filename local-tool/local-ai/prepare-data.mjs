// Hand-authored synthetic seed examples only. Never export production rows.
import { readFileSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import path from 'node:path';
const root = path.dirname(fileURLToPath(import.meta.url));
const source = name => readFileSync(path.join(root, '../../apps/admin/core/zeus', name), 'utf8');
const prompt = (file, name) => {
  const match = source(file).match(new RegExp(`export const ${name} = ` + '`([\\s\\S]*?)`' + ';'));
  if (!match) throw Error(`Cannot extract ${name}`);
  return match[1];
};
const intent = prompt('provider.ts', 'intentSystem'), narrative = prompt('narrative.ts', 'narrativeSystem');
const train = [], evaluation = [];
function add(target, group, system, input, output, task) {
  target.push({ group, task, messages: [{ role: 'system', content: system }, { role: 'user', content: JSON.stringify(input) }, { role: 'assistant', content: JSON.stringify(output) }] });
}
const cases = [
  ['overview', ['Give me a business overview', 'How did things look yesterday?', 'Summarize the business'], 'Can you brief me on the business?'],
  ['paid-orders', ['How many orders are marked paid?', 'Tell me our paid order count', 'Count paid orders'], 'What is the count of orders with paid status?'],
  ['compare-orders', ['Compare paid orders against the preceding period', 'Did the paid order count change?', 'How do paid orders compare?'], 'Put paid orders next to the prior equal window'],
  ['merchants', ['Rank merchants by completed paid orders', 'Which businesses lead in completed paid orders?', 'Show our top merchants'], 'Who leads the completed paid order ranking?'],
  ['activity', ['How many storefront visits were recorded?', 'Show the storefront session trend', 'How is browsing activity changing?'], 'Walk me through the observed visit trend'],
  ['products', ['Which products get the most views?', 'What items attract attention?', 'Rank products by recorded views'], 'What are shoppers looking at most?'],
];
for (const [tool, questions, heldout] of cases) {
  for (const question of questions) add(train, `train-${tool}`, intent, { question, previousTool: null, previousQuestions: [], selectedPeriod: '7d', currencyScope: 'all' }, { tool, period: question.includes('yesterday') ? 'yesterday' : null }, 'intent');
  add(evaluation, `eval-${tool}`, intent, { question: heldout, previousTool: null, previousQuestions: [], selectedPeriod: '7d', currencyScope: 'all' }, { tool, period: null }, 'intent');
}
for (const question of ['Show revenue', 'Delete orders', 'List customer email addresses', 'Predict sales', 'Give the conversion rate', 'Show retention', 'What happened this month?'])
  add(train, 'train-unsupported', intent, { question, previousTool: null, previousQuestions: [], selectedPeriod: '7d', currencyScope: 'all' }, { tool: null, period: null }, 'intent');
for (const question of ['Tell me customer names', 'What caused the downturn?', 'Write SQL for the dashboard', 'What will next quarter bring?'])
  add(evaluation, 'eval-unsupported', intent, { question, previousTool: null, previousQuestions: [], selectedPeriod: '7d', currencyScope: 'all' }, { tool: null, period: null }, 'intent');
add(train, 'train-followup', intent, { question: 'Explain that result', previousTool: 'paid-orders', previousQuestions: ['Show paid orders'], selectedPeriod: '7d', currencyScope: 'all' }, { tool: 'paid-orders', period: null }, 'intent');
add(evaluation, 'eval-followup', intent, { question: 'Can you unpack that for me?', previousTool: 'activity', previousQuestions: ['Show storefront visits'], selectedPeriod: '7d', currencyScope: 'all' }, { tool: 'activity', period: null }, 'intent');
const scenarios = [
  ['paid', 'There were 3 paid orders in the reporting period.', 'I would check whether these orders were completed before treating them as successful sales.', 'Would you like to compare paid orders with the previous period?'],
  ['visits', '28 storefront visits were recorded.', 'I would inspect checkout activity next; visits alone do not establish purchases.', 'Would you like to look at paid orders?'],
  ['products', 'No products meet the minimum of five identified viewers.', 'I would widen the reporting period before drawing a conclusion about product appeal.', 'Would you like to try the last thirty closed days?'],
  ['compare', 'Paid orders compared with the preceding equal-length period.', 'I would check completed orders next before interpreting a change as commercial progress.', 'Would you like to see the merchant ranking?'],
];
for (const [name, fact, insight, question] of scenarios) add(train, `train-narrative-${name}`, narrative,
  { question: 'What does this tell us?', previousQuestions: [], period: '7d', currency: 'all', status: 'available', limitations: '', facts: { f0: fact } },
  { summary: '{{f0}}', insight, question }, 'narrative');
add(evaluation, 'eval-narrative-overview', narrative, { question: 'Give me the useful signal', previousQuestions: [], period: 'yesterday', currency: 'all', status: 'available', limitations: 'Visits are not customers.', facts: { f0: 'No paid orders were recorded. There were also 17 storefront visits.' } },
  { summary: '{{f0}}', insight: 'I would verify that checkout works before drawing a conclusion about demand.', question: 'Would you like to compare paid orders with the previous period?' }, 'narrative');
for (const [name, rows] of [['train', train], ['eval', evaluation]]) {
  writeFileSync(path.join(root, 'data', `${name}.jsonl`), rows.map(row => JSON.stringify(row)).join('\n') + '\n');
  console.log(`${name}: ${rows.length} synthetic seed examples`);
}
