const fs = require('node:fs');

const files = [
  'CONTRIBUTOR.md',
  'docs/en/community/CONTRIBUTOR.md',
  'docs/zh/community/CONTRIBUTOR.md',
];

async function firstContributions(github, repo) {
  const firstByUser = new Map();
  const pages = github.paginate.iterator(github.rest.pulls.list, {
    ...repo,
    state : 'closed',
    sort : 'created',
    direction : 'asc',
    per_page : 100,
  });
  for await (const {data} of pages) {
    for (const pr of data) {
      if (!pr.merged_at || pr.user?.type !== 'User')
        continue;
      const first = firstByUser.get(pr.user.id);
      if (!first || pr.merged_at < first.merged_at ||
          (pr.merged_at === first.merged_at && pr.number < first.number)) {
        firstByUser.set(pr.user.id, pr);
      }
    }
  }
  return Array.from(firstByUser.values())
      .sort((a, b) =>
                b.merged_at.localeCompare(a.merged_at) || b.number - a.number)
      .map(pr => {
        const date = pr.merged_at.slice(0, 10);
        const profile = pr.user.html_url;
        const pull = pr.html_url;
        const cells = `[${pr.user.login}](${profile}) | ${date} | [#${
            pr.number}](${pull}) |`;
        return {date, profile, pull, cells};
      });
}

const header = '| No. | Contributor | First Contribution Date | PR |';
const rowPattern =
    /^\| \d+ \| (?<cells>\[[^\]]+\]\((?<profile>[^)]+)\) \| (?<date>\d{4}-\d{2}-\d{2}) \| \[#\d+\]\((?<pull>[^)]+)\) \|)$/;

function updateTable(content, contributions, file) {
  const lines = content.split('\n');
  const table = lines.indexOf(header);
  const updated =
      lines.findIndex(line => /^Updated on \d{4}-\d{2}-\d{2}:$/.test(line));
  if (updated < 0 || updated >= table ||
      !/^\|[-| ]+\|$/.test(lines[table + 1])) {
    throw new Error(`Cannot locate the contributor table in ${file}`);
  }

  const rows = [...contributions ];
  const profiles = new Set(rows.map(row => row.profile.toLowerCase()));
  const pulls = new Set(rows.map(row => row.pull));
  const start = table + 2;
  let end = start;
  while (lines[end]?.startsWith('|')) {
    const row = rowPattern.exec(lines[end])?.groups;
    if (!row)
      throw new Error(
          `Unrecognized contributor row in ${file} at line ${end + 1}`);
    // Retain this page's historical entries, including accounts from earlier
    // platforms.
    if (!profiles.has(row.profile.toLowerCase()) && !pulls.has(row.pull))
      rows.push(row);
    end++;
  }
  if (!rows.length)
    return content;
  rows.sort((a, b) => b.date.localeCompare(a.date));
  lines.splice(start, end - start,
               ...rows.map((row, i) => `| ${rows.length - i} | ${row.cells}`));
  // A rerun with the same contributions must produce the same document.
  const latest = `Updated on ${rows[0].date}:`;
  if (latest > lines[updated])
    lines[updated] = latest;
  return lines.join('\n');
}

module.exports = async function updateContributors(github, repo) {
  const contributions = await firstContributions(github, repo);
  const changes = new Map();
  for (const file of files) {
    const content = fs.readFileSync(file, 'utf8');
    const updated = updateTable(content, contributions, file);
    if (updated !== content)
      changes.set(file, updated);
  }
  for (const [file, updated] of changes)
    fs.writeFileSync(file, updated);
  console.log(`Found ${contributions.length} GitHub contributors. Updated ${
      changes.size} file(s).`);
};
