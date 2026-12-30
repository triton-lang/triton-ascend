/**
 * Pure-static documentation checks that do not need AI/model inference.
 *
 * Rules implemented:
 *  1. cjk-spacing          No whitespace between CJK characters and Latin
 *                          letters/digits/code spans/brackets.
 *  2. product-casing       Product names use the canonical casing
 *                          (Triton Ascend, Ascend, CANN, Atlas, MindStudio).
 *  3. punctuation-mixing   Do not mix ASCII punctuation into Chinese text or
 *                          full-width punctuation into English-only text.
 *  4. fence-language       Strongly inferred code-block languages must match
 *                          the fenced-code info string (python/shell/cmake/c).
 *  5. list-punctuation     In Chinese docs, a multi-item list uses "；" for
 *                          non-final items and "。" for the final item. Only
 *                          items that already end with punctuation are checked.
 *
 * Not implemented here because they are already covered by the docs gate or
 * are not reliable with pure code:
 *  - English typos: codespell-check in the docs gate.
 *  - Link/anchor validity: link-validity-check / resource-existence-check.
 *  - Heading hierarchy (start at H1, no level jumps): markdownlint MD001/MD041.
 *  - Chinese typos: requires a dictionary/model, not pure code.
 *
 * In a PR run only added/changed lines are checked; --check-all checks whole
 * files (workflow_dispatch).
 *
 * Usage:
 *   node check_doc_rules.js --repo . --base-ref origin/main
 *   node check_doc_rules.js --repo . --check-all
 *   node check_doc_rules.js --repo . --base-ref HEAD^ --include-worktree
 */
'use strict';

const {execFileSync} = require('child_process');
const fs = require('fs');
const path = require('path');

const CJK = '\\u4e00-\\u9fff';
const PRODUCTS = [
  {
    canonical : 'Triton Ascend',
    re : new RegExp('\\btriton[ \\t]+ascend\\b', 'gi')
  },
  {canonical : 'Ascend', re : new RegExp('\\bascend\\b', 'gi')},
  {canonical : 'CANN', re : new RegExp('\\bcann\\b', 'gi')},
  {canonical : 'Atlas', re : new RegExp('\\batlas\\b', 'gi')},
  {canonical : 'MindStudio', re : new RegExp('\\bmindstudio\\b', 'gi')}
];
const SKIP_PRODUCT_ADJACENT = /[-_./\\]/;
const SPACING_RE = new RegExp(
    `[${CJK}][ \\t]+[A-Za-z0-9\`\\[\\]]|[A-Za-z0-9\`\\[\\]][ \\t]+[${CJK}]`);
const ASCII_IN_CJK_RE = new RegExp(`[${CJK}][,;:!?]|[,;:!?][${CJK}]`);
const FULLWIDTH_PUNCT_RE = /[，。；：！？]/;
const CJK_RE = new RegExp(`[${CJK}]`);
const HEADING_NUMBER_RE = /^[ \t]{0,3}#{1,6}[ \t]+\d+(?:\.\d+)*[ \t]+/;
const SECTION_NUMBER_RE = /^\d+(?:\.\d+)+[ \t]+/;
const MAX_FILE_BYTES = 5 * 1024 * 1024;
const MAX_LINE_LENGTH = 8192;
const GIT_MAX_BUFFER = 16 * 1024 * 1024;
const EXCLUDED_PREFIXES = [ '.github/', 'include/', 'third_party/' ];
let EXTRA_GIT_ARGS = [];

function parseArgs(argv) {
  const args = {
    repo : process.cwd(),
    baseRef : 'HEAD',
    checkAll : false,
    includeWorktree : false
  };
  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    if (arg === '--repo') {
      args.repo = argv[++i];
      if (typeof args.repo !== 'string') {
        console.error('Missing value for --repo');
        process.exit(2);
      }
    } else if (arg.startsWith('--repo='))
      args.repo = arg.slice(7);
    else if (arg === '--base-ref') {
      args.baseRef = argv[++i];
      if (typeof args.baseRef !== 'string') {
        console.error('Missing value for --base-ref');
        process.exit(2);
      }
    } else if (arg.startsWith('--base-ref='))
      args.baseRef = arg.slice(11);
    else if (arg === '--check-all')
      args.checkAll = true;
    else if (arg === '--include-worktree')
      args.includeWorktree = true;
    else if (arg === '--help' || arg === '-h') {
      console.log(
          'Usage: node check_doc_rules.js --repo <path> [--base-ref <ref>] [--check-all] [--include-worktree]');
      process.exit(0);
    } else {
      console.error(`Unknown argument: ${stripControl(arg)}`);
      process.exit(2);
    }
  }
  if (typeof args.repo !== 'string' || !args.repo) {
    console.error('Missing value for --repo');
    process.exit(2);
  }
  args.repo = path.resolve(args.repo);
  if (!fs.existsSync(args.repo) || !fs.statSync(args.repo).isDirectory()) {
    console.error(`Invalid repository path: ${stripControl(args.repo)}`);
    process.exit(2);
  }
  if (!args.checkAll) {
    if (!args.baseRef || /^-/.test(args.baseRef) ||
        /[\s\x00-\x1f]/.test(args.baseRef)) {
      console.error(`Invalid base ref: ${JSON.stringify(args.baseRef)}`);
      process.exit(2);
    }
  }
  return args;
}

function git(repo, args) {
  return execFileSync('git',
                      [
                        '-C', repo, '-c', 'core.fsmonitor=false', '-c',
                        'core.attributesFile=/dev/null', ...EXTRA_GIT_ARGS,
                        ...args
                      ],
                      {
                        encoding : 'utf8',
                        maxBuffer : GIT_MAX_BUFFER,
                        env : {...process.env, GIT_ATTR_NOSYSTEM : '1'}
                      });
}

function buildFilterArgs(repo) {
  const names = new Set();
  const readAttributes = (file) => {
    try {
      const st = fs.lstatSync(file);
      if (!st.isFile() || st.isSymbolicLink())
        return;
      const text = fs.readFileSync(file, 'utf8');
      for (const match of text.matchAll(/(?:^|\s)filter=([A-Za-z0-9_.-]+)/g))
        names.add(match[1]);
    } catch {
    }
  };
  try {
    const out = execFileSync('git',
                             [
                               '-C', repo, '-c', 'core.fsmonitor=false', '-c',
                               'core.attributesFile=/dev/null', 'ls-files',
                               '-z', '*.gitattributes'
                             ],
                             {encoding : 'utf8', maxBuffer : GIT_MAX_BUFFER});
    for (const rel of out.split('\0')) {
      if (rel)
        readAttributes(path.join(repo, rel));
    }
  } catch {
  }
  readAttributes(path.join(repo, '.git/info/attributes'));
  const args = [];
  for (const name of names)
    args.push('-c', `filter.${name}.clean=cat`, '-c',
              `filter.${name}.process=`);
  return args;
}

function isExcludedPath(file) {
  return EXCLUDED_PREFIXES.some((prefix) => file.startsWith(prefix));
}

function listAllMarkdown(repo) {
  return git(repo,
             [
               '-c', 'core.quotepath=false', 'ls-files', '-z', '*.md', '*.mdx'
             ])
      .split('\0')
      .filter((file) => file && !isExcludedPath(file));
}

function resolveBaseRef(repo, baseRef) {
  const oid =
      git(repo, [ 'rev-parse', '--verify', `${baseRef}^{commit}` ]).trim();
  if (!/^[0-9a-f]{40,64}$/i.test(oid)) {
    console.error(
        `Invalid base ref (not a commit): ${JSON.stringify(baseRef)}`);
    process.exit(2);
  }
  return oid;
}

function diffRange(repo, baseOid, includeWorktree) {
  if (!includeWorktree)
    return `${baseOid}...HEAD`;
  const mergeBase = git(repo, [ 'merge-base', baseOid, 'HEAD' ]).trim();
  return mergeBase || baseOid;
}

function listChangedMarkdown(repo, baseOid, includeWorktree) {
  const range = diffRange(repo, baseOid, includeWorktree);
  const out = git(repo, [
    '-c', 'core.quotepath=false', 'diff', '--no-ext-diff', '--no-textconv',
    '--diff-filter=AMR', '--name-only', '-z', range
  ]);
  return out.split('\0').filter((file) => file && /\.(md|mdx)$/.test(file) &&
                                          !isExcludedPath(file));
}

function addedLinesByFile(repo, baseOid, includeWorktree, files) {
  const map = new Map();
  if (!files.length)
    return map;
  const range = diffRange(repo, baseOid, includeWorktree);
  for (const file of files) {
    const out = git(repo, [
      '-c', 'core.quotepath=false', 'diff', '--no-ext-diff', '--no-textconv',
      '-U0', range, '--', file
    ]);
    const lines = new Set();
    let newLine = 0;
    for (const line of out.split('\n')) {
      if (line.startsWith('@@')) {
        const match = line.match(/\+(\d+)/);
        newLine = match ? Number(match[1]) : 0;
      } else if (line.startsWith('+') && !line.startsWith('+++')) {
        lines.add(newLine);
        newLine += 1;
      } else if (line.startsWith(' ')) {
        newLine += 1;
      }
    }
    map.set(file, lines);
  }
  return map;
}

const MASK = 'x';

function stripBlockquote(line) { return line.replace(/^\s*(?:>\s?)+/, ''); }

function stripInlineCode(line) {
  const runs = [];
  for (let i = 0; i < line.length;) {
    if (line[i] !== '`') {
      i += 1;
      continue;
    }
    let j = i;
    while (j < line.length && line[j] === '`')
      j += 1;
    runs.push({start : i, end : j, len : j - i});
    i = j;
  }
  if (!runs.length)
    return line;

  const byLength = new Map();
  runs.forEach((run, index) => {
    if (!byLength.has(run.len))
      byLength.set(run.len, []);
    byLength.get(run.len).push(index);
  });
  const intervals = [];
  for (const indexes of byLength.values()) {
    for (let k = 0; k + 1 < indexes.length; k += 2) {
      const open = runs[indexes[k]];
      const close = runs[indexes[k + 1]];
      intervals.push([ open.start, close.end ]);
    }
  }
  if (!intervals.length)
    return line;
  intervals.sort((a, b) => a[0] - b[0]);
  const parts = [];
  let cursor = 0;
  for (let [start, end] of intervals) {
    if (end <= cursor)
      continue;
    if (start < cursor)
      start = cursor;
    parts.push(line.slice(cursor, start), MASK);
    cursor = end;
  }
  parts.push(line.slice(cursor));
  return parts.join('');
}

function stripLinkTargets(line) {
  return line.replace(/\]\([^)]*\)/g, ']')
      .replace(/<https?:\/\/[^>]+>/g, MASK)
      .replace(/https?:\/\/[^\s<>()\[\]{}"'`，。；：！？、]+/g, MASK);
}

function proseOf(line) { return stripLinkTargets(stripInlineCode(line)); }

function isUrlAdjacent(text, index, length) {
  const before = text.slice(Math.max(0, index - 12), index);
  const after = text.slice(index + length, index + length + 12);
  return /(?:https?:\/\/|www\.)/i.test(before) &&
         !/\s/.test(after + text[index + length] || '');
}

function stripControl(value) {
  return String(value).replace(/[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]/g, '?');
}

function escapeWorkflowData(value) {
  return stripControl(value)
      .replace(/%/g, '%25')
      .replace(/\r/g, '%0D')
      .replace(/\n/g, '%0A');
}

function escapeWorkflowProperty(value) {
  return escapeWorkflowData(value).replace(/:/g, '%3A').replace(/,/g, '%2C');
}

function mdCell(value) {
  const escaped = stripControl(value)
                      .replace(/&/g, '&amp;')
                      .replace(/</g, '&lt;')
                      .replace(/>/g, '&gt;')
                      .replace(/"/g, '&quot;')
                      .replace(/\|/g, '&#124;')
                      .replace(/[\r\n]+/g, ' ');
  return `<code>${escaped}</code>`;
}

function readRepoFile(repoReal, relFile) {
  const abs = path.resolve(repoReal, relFile);
  let real;
  try {
    real = fs.realpathSync(abs);
  } catch {
    return null;
  }
  const prefix = repoReal.endsWith(path.sep) ? repoReal : repoReal + path.sep;
  if (real !== repoReal && !real.startsWith(prefix))
    return null;
  let fd;
  try {
    fd = fs.openSync(real,
                     fs.constants.O_RDONLY | (fs.constants.O_NOFOLLOW || 0));
    const st = fs.fstatSync(fd);
    if (!st.isFile() || st.size > MAX_FILE_BYTES)
      return null;
    return fs.readFileSync(fd, 'utf8');
  } catch {
    return null;
  } finally {
    if (fd !== undefined) {
      try {
        fs.closeSync(fd);
      } catch {
      }
    }
  }
}

function fenceLanguage(tag, contentLines) {
  const normalized = (tag || '').toLowerCase().replace(/\{.*$/, '');
  if (!normalized)
    return null;
  if (normalized === 'diff' || normalized === 'patch')
    return null;
  const meaningful = contentLines.map((line) => line.trim())
                         .filter((line) => line && !line.startsWith('//'));
  const head = meaningful.slice(0, 12).join('\n');
  const hasTritonJit =
      contentLines.some((line) => line.includes('@triton.jit'));

  const pythonTags = [ 'python', 'py', 'python3' ];
  const shellTags =
      [ 'bash', 'sh', 'shell', 'console', 'zsh', 'shell-session' ];
  const cTags = [ 'c', 'cpp', 'c++', 'cxx' ];

  const looksShell =
      /^(?:#!.*\b(?:ba|z)?sh\b|\$\s|source\s+[^=\s]|export\s+[A-Za-z_]\w*=*|pip3?\s+install|python3?\s+\S|git\s+(?:clone|checkout|diff|status)|docker\s+(?:run|pull|build)|msprof\s)/m
          .test(head);
  if (looksShell)
    return shellTags.includes(normalized) ? null : 'shell';

  const looksPython =
      /(^|\n)\s*(?:import\s+[A-Za-z_]|from\s+[A-Za-z_]\w*\s+import\s|def\s+[A-Za-z_]\w*\s*\(|class\s+[A-Za-z_]\w*\s*[(:]|@[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*\s*(?:\(|$))/m
          .test(head) ||
      hasTritonJit;
  if (looksPython)
    return pythonTags.includes(normalized) ? null : 'python';

  if (/\b(?:cmake_minimum_required|add_executable|add_library|project)\s*\(/
          .test(head) &&
      normalized !== 'cmake') {
    return 'cmake';
  }
  if (/#include\s*[<"]|int\s+main\s*\(/.test(head) &&
      !cTags.includes(normalized))
    return 'c/cpp';
  return null;
}

function analyzeFile(relFile, lines, targetLines) {
  const findings = [];
  const isTarget = (lineNo) => targetLines === null || targetLines.has(lineNo);
  const isChineseDoc = relFile.startsWith('docs/zh/');
  const inFence = new Uint8Array(lines.length + 1);

  let fence = false;
  let fenceLine = 0;
  let fenceTag = '';
  let fenceContent = [];

  for (let i = 0; i < lines.length; i += 1) {
    const lineNo = i + 1;
    const raw = lines[i];
    const stripped = stripBlockquote(raw);
    const fenceMatch = stripped.match(/^\s*(`{3,}|~{3,})\s*([^\s`]*)/);

    if (!fence && fenceMatch) {
      fence = true;
      fenceLine = lineNo;
      fenceTag = fenceMatch[2] || '';
      fenceContent = [];
      inFence[lineNo] = 1;
      continue;
    }
    if (fence) {
      inFence[lineNo] = 1;
      if (fenceMatch) {
        if (isTarget(fenceLine)) {
          const inferred = fenceLanguage(fenceTag, fenceContent);
          if (inferred) {
            const safeTag =
                String(fenceTag).replace(/[^\w.+#/-]/g, '?').slice(0, 64);
            findings.push({
              file : relFile,
              line : fenceLine,
              rule : 'fence-language',
              message : `code block is written in ${inferred} but is tagged "${
                  safeTag}"`
            });
          }
        }
        fence = false;
      } else if (stripped.length <= MAX_LINE_LENGTH) {
        fenceContent.push(stripped);
      }
      continue;
    }

    if (!isTarget(lineNo))
      continue;
    if (raw.length > MAX_LINE_LENGTH)
      continue;
    const prose = proseOf(raw)
                      .replace(HEADING_NUMBER_RE, '')
                      .replace(SECTION_NUMBER_RE, '');
    if (!prose.trim())
      continue;

    if (SPACING_RE.test(prose)) {
      findings.push({
        file : relFile,
        line : lineNo,
        rule : 'cjk-spacing',
        message :
            'do not put spaces between Chinese and Latin letters/digits/code'
      });
    }

    if (ASCII_IN_CJK_RE.test(prose)) {
      findings.push({
        file : relFile,
        line : lineNo,
        rule : 'punctuation-mixing',
        message :
            'Chinese text uses ASCII punctuation; use full-width punctuation instead'
      });
    } else if (!CJK_RE.test(prose) && /[A-Za-z]{2,}/.test(prose) &&
               FULLWIDTH_PUNCT_RE.test(prose)) {
      findings.push({
        file : relFile,
        line : lineNo,
        rule : 'punctuation-mixing',
        message :
            'English text uses full-width punctuation; use ASCII punctuation instead'
      });
    }

    for (const product of PRODUCTS) {
      const re = new RegExp(product.re.source, 'gi');
      let match;
      while ((match = re.exec(prose)) !== null) {
        const before = prose[match.index - 1] || '';
        const after = prose[match.index + match[0].length] || '';
        if (SKIP_PRODUCT_ADJACENT.test(before) ||
            SKIP_PRODUCT_ADJACENT.test(after))
          continue;
        const before2 = prose.slice(Math.max(0, match.index - 2), match.index);
        const after2 = prose.slice(match.index + match[0].length,
                                   match.index + match[0].length + 2);
        if (before2 === '::' || after2 === '::')
          continue;
        if (isUrlAdjacent(prose, match.index, match[0].length))
          continue;
        if (match[0] !== product.canonical) {
          const found = String(match[0].trim()).slice(0, 80);
          findings.push({
            file : relFile,
            line : lineNo,
            rule : 'product-casing',
            message : `use "${product.canonical}" instead of "${found}"`
          });
        }
      }
    }
  }

  if (isChineseDoc) {
    const items = [];
    let block = 0;
    let lastItemLine = -2;
    for (let i = 0; i < lines.length; i += 1) {
      const lineNo = i + 1;
      if (inFence[lineNo])
        continue;
      if (lines[i].length > MAX_LINE_LENGTH)
        continue;
      const stripped = stripBlockquote(lines[i]);
      const match = stripped.match(/^(\s*)([-*+]|\d+\.)\s+(.+)$/);
      if (match) {
        if (lineNo !== lastItemLine + 1)
          block += 1;
        lastItemLine = lineNo;
        items.push(
            {lineNo, block, indent : match[1].length, text : match[3].trim()});
      }
    }
    for (let i = 0; i < items.length; i += 1) {
      const item = items[i];
      if (!isTarget(item.lineNo))
        continue;
      const terminal = item.text.slice(-1);
      if (!/[，,。.；;]/.test(terminal))
        continue;
      let nextSibling = null;
      for (let j = i + 1; j < items.length; j += 1) {
        if (items[j].block !== item.block)
          break;
        if (items[j].indent < item.indent)
          break;
        if (items[j].indent === item.indent) {
          nextSibling = items[j];
          break;
        }
      }
      if (nextSibling) {
        if (terminal === '，' || terminal === ',') {
          findings.push({
            file : relFile,
            line : item.lineNo,
            rule : 'list-punctuation',
            message : 'non-final list item should end with "；"'
          });
        } else if (terminal === '。' || terminal === '.') {
          findings.push({
            file : relFile,
            line : item.lineNo,
            rule : 'list-punctuation',
            message : 'non-final list item should end with "；"'
          });
        }
      } else if (terminal === '；' || terminal === ';' || terminal === '，' ||
                 terminal === ',') {
        findings.push({
          file : relFile,
          line : item.lineNo,
          rule : 'list-punctuation',
          message : 'final list item should end with "。"'
        });
      }
    }
  }

  return findings;
}

function main() {
  const args = parseArgs(process.argv.slice(2));
  const repoReal = fs.realpathSync(args.repo);
  EXTRA_GIT_ARGS = buildFilterArgs(args.repo);
  let files;
  let targets = null;

  if (args.checkAll) {
    files = listAllMarkdown(args.repo);
  } else {
    const baseOid = resolveBaseRef(args.repo, args.baseRef);
    files = listChangedMarkdown(args.repo, baseOid, args.includeWorktree);
    const added =
        addedLinesByFile(args.repo, baseOid, args.includeWorktree, files);
    targets = new Map();
    for (const file of files)
      targets.set(file, added.get(file) || new Set());
  }

  files =
      files.filter((file) => !/(?:menu|CONTRIBUTOR|MAINTAINERS)/.test(file));

  const findings = [];
  for (const file of files) {
    const content = readRepoFile(repoReal, file);
    if (content === null) {
      console.error(`::warning file=${
          escapeWorkflowProperty(
              file)}::skipped (symlink, outside repository, or too large)`);
      continue;
    }
    const lines = content.split(/\r?\n/);
    const targetLines = args.checkAll ? null : targets.get(file);
    if (!args.checkAll && (!targetLines || targetLines.size === 0))
      continue;
    findings.push(...analyzeFile(file, lines, targetLines));
  }

  if (findings.length) {
    for (const finding of findings) {
      const fileProp = escapeWorkflowProperty(finding.file);
      const message = escapeWorkflowData(finding.message);
      console.log(`::error file=${fileProp},line=${Number(finding.line)}::[${
          finding.rule}] ${message}`);
    }
    const summaryPath = process.env.GITHUB_STEP_SUMMARY;
    if (summaryPath && process.env.GITHUB_ACTIONS === 'true') {
      let summaryOk = false;
      try {
        const st = fs.lstatSync(summaryPath);
        summaryOk = st.isFile() && !st.isSymbolicLink();
      } catch {
      }
      if (summaryOk) {
        const lines = [
          '### Documentation style checks', '',
          `Found ${findings.length} issue(s):`, '',
          '| File | Line | Rule | Message |', '| --- | --- | --- | --- |'
        ];
        for (const finding of findings.slice(0, 200)) {
          lines.push(`| ${mdCell(finding.file)} | ${Number(finding.line)} | ${
              mdCell(finding.rule)} | ${mdCell(finding.message)} |`);
        }
        fs.appendFileSync(summaryPath, `${lines.join('\n')}\n`);
      }
    }
    console.error(
        `Documentation style checks failed: ${findings.length} issue(s).`);
    process.exit(1);
  }

  console.log(`Documentation style checks passed (${files.length} file(s)).`);
}

main();
