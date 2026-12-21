(function () {
  'use strict';

  var I18N = {
    en: {
      treemap: 'Block Heatmap',
      wafer: 'Prefix Wafer',
      colorRegion: 'Region Heat',
      colorCache: 'Prefix Cache',
      colorDiag: 'Hotspots',
      filterPlaceholder: 'Filter blocks, hash, tool ID...',
      allRegions: 'All Regions',
      loadJson: 'Load JSON',
      exportJson: 'Export JSON',
      themeDark: 'Dark',
      themeLight: 'Light',
      promptTok: 'Prompt',
      cached: 'Cached',
      newIn: 'New',
      winUsed: 'Window',
      completion: 'Output',
      ribbonLabel: 'Prompt Prefix Sequence',
      cacheHorizon: 'Cache break',
      zoomBack: 'All Regions',
      escHint: 'Esc to reset',
      selectHint: 'Select any block on the heatmap or prompt sequence ribbon to inspect.',
      tokens: 'Tokens',
      cacheStat: 'Prefix Cache',
      coord: 'Offset / Order',
      density: 'Chars / Density',
      hash: 'Hash',
      role: 'Role',
      harness: 'Harness',
      linkedCalls: 'Linked calls',
      tabPayload: 'Payload',
      tabSpans: 'Spans',
      tabMedia: 'Media',
      copy: 'Copy',
      copied: 'Copied',
      wrap: 'Wrap',
      prettyJson: 'Format JSON',
      rawText: 'Raw',
      expandAll: 'Show full content',
      summaryOnlyNote: 'SummaryOnly telemetry mode omitted body text (exact token count, char_count, and content_hash preserved).',
      emptyContent: 'No text body recorded.',
      truncatedNote: 'Truncated by max_content_chars',
      tabInsights: 'Diagnostic Insights',
      tabLedger: 'Context Ledger',
      insightsCache: 'Prefix Cache',
      insightsTools: 'Tools & MCP',
      insightsRedundancy: 'Redundancy',
      insightsConv: 'Turns',
      staticPrefix: 'Static prefix',
      headroom: 'Headroom',
      prefixBreak: 'Cache break',
      declaredTools: 'Declared',
      unusedRatio: 'Unused',
      wastedTokens: 'Wasted',
      turnsLabel: 'Turns',
      compactions: 'Compactions',
      lanePrefix: 'Static Prefix',
      laneTurn: 'Turn',
      colTitle: 'Block',
      colRegion: 'Region',
      colOrder: 'Order',
      colOffset: 'Offset',
      colTokens: 'Tokens',
      colCache: 'Cache',
      colDensity: 'Ch/Tok',
      clusterMore: 'smaller blocks',
      degradedTitle: 'Degraded or unsupported report',
      noMatch: 'No context blocks match the active filter.',
      dropPrompt: 'Drop a spolia Schema v1 JSON report to inspect',
      invalidJson: 'Could not parse file as a spolia Schema v1 JSON report.',
      hit: 'Hit',
      partial: 'Partial',
      miss: 'Miss',
      err: 'Error',
      noFindings: 'No issues detected.',
      cat_system: 'System Prompt',
      cat_tool: 'Tools',
      cat_skill: 'Skills',
      cat_file: 'Files',
      cat_tool_call: 'Tool Calls',
      cat_tool_result: 'Tool Results',
      cat_message: 'Messages',
      mediaTok: 'Multimodal',
      textMediaSplit: 'Text / Media',
      copySlotCmd: 'Copy CLI',
      mod_image: 'Image',
      mod_audio: 'Audio',
      mod_video: 'Video',
      mod_document: 'Document'
    },
    'zh-CN': {
      treemap: '方块热力图',
      wafer: '前缀晶圆',
      colorRegion: '区域热度',
      colorCache: '缓存状态',
      colorDiag: '诊断热点',
      filterPlaceholder: '筛选标题、哈希、工具 ID...',
      allRegions: '全部区域',
      loadJson: '载入 JSON',
      exportJson: '导出 JSON',
      themeDark: '深色',
      themeLight: '浅色',
      promptTok: '输入 Token',
      cached: '缓存命中',
      newIn: '新增输入',
      winUsed: '窗口占用',
      completion: '输出',
      ribbonLabel: '提示词前缀顺序带',
      cacheHorizon: '缓存断裂',
      zoomBack: '返回全部区域',
      escHint: '按 Esc 重置',
      selectHint: '点击热力方块或顶部前缀顺序带，检视 Token 归因、分片坐标与正文载荷。',
      tokens: 'Token / 占比',
      cacheStat: '前缀缓存',
      coord: '偏移 / 顺序',
      density: '字符 / 密度',
      hash: '哈希',
      role: '角色',
      harness: '框架',
      linkedCalls: '关联调用',
      tabPayload: '正文载荷',
      tabSpans: '合并分片',
      tabMedia: '媒体附件',
      copy: '复制',
      copied: '已复制',
      wrap: '自动换行',
      prettyJson: 'JSON 格式化',
      rawText: '原文',
      expandAll: '展开完整正文',
      summaryOnlyNote: 'SummaryOnly 遥测模式未携带正文（已保留精确 Token 数、字符数与内容哈希）。',
      emptyContent: '当前条目无文本内容。',
      truncatedNote: '已按 max_content_chars 截断',
      tabInsights: '诊断洞察',
      tabLedger: '全量上下文账本',
      insightsCache: '前缀缓存',
      insightsTools: '工具与 MCP',
      insightsRedundancy: '冗余与密度',
      insightsConv: '轮次演进',
      staticPrefix: '静态前缀',
      headroom: '可缓存余量',
      prefixBreak: '缓存断裂点',
      declaredTools: '已声明',
      unusedRatio: '未调用',
      wastedTokens: '冗余浪费',
      turnsLabel: '轮次',
      compactions: '压缩',
      lanePrefix: '静态前缀区',
      laneTurn: '轮次',
      colTitle: '上下文块',
      colRegion: '区域',
      colOrder: '顺序',
      colOffset: '偏移',
      colTokens: 'Tokens',
      colCache: '缓存',
      colDensity: '字/Tok',
      clusterMore: '个较小块',
      degradedTitle: '降级或暂不支持的请求报告',
      noMatch: '当前筛选条件下没有匹配的上下文块。',
      dropPrompt: '拖入任意 spolia Schema v1 JSON 报告即可离线检视',
      invalidJson: '无法解析为有效的 spolia Schema v1 JSON 报告。',
      hit: '命中',
      partial: '部分',
      miss: '未中',
      err: '报错',
      noFindings: '未检测到异常信号。',
      cat_system: '系统提示词',
      cat_tool: '工具',
      cat_skill: '技能',
      cat_file: '文件',
      cat_tool_call: '工具调用',
      cat_tool_result: '工具结果',
      cat_message: '消息内容',
      mediaTok: '多模态',
      textMediaSplit: '文本 / 媒体',
      copySlotCmd: '复制提取命令',
      mod_image: '图片',
      mod_audio: '音频',
      mod_video: '视频',
      mod_document: '文档'
    }
  };

  var STATIC_LOCALE_PAIRS = [
    ['Agent Prompt', 'agent 提示词'],
    ['Upstream Injected Context', '渠道/上游额外注入'],
    ['Gateway rewrite or upstream overhead', '网关改写或上游附加开销'],
    ['Server-Held History Context', '服务端留存历史上下文'],
    ['MCP Toolset', 'MCP 工具集'],
    ['Tool Namespace', '工具命名空间'],
    ['Encrypted Reasoning', '加密思考链'],
    ['Context Compaction Summary', '上下文压缩摘要'],
    ['History Item Reference', '历史项引用'],
    ['System Reminder', '系统提醒'],
    ['MCP Server Instructions', 'MCP 服务说明'],
    ['Deferred Tools Notice', '延迟加载工具清单'],
    ['MCP Servers Notice', 'MCP 服务状态通知'],
    ['Subagent Types Notice', '子智能体类型清单'],
    ['Runtime State Reminder', '运行时状态提醒'],
    ['IDE Context', 'IDE 上下文'],
    ['Runtime Context', '运行时上下文'],
    ['Dynamic Runtime Context', '动态运行时上下文'],
    ['Request payload does not contain supported dialog messages', '请求报文不包含受支持的对话消息，暂不支持上下文分析']
  ];

  var STATIC_EN_TO_ZH = Object.create(null);
  var STATIC_ZH_TO_EN = Object.create(null);
  (function () {
    for (var i = 0; i < STATIC_LOCALE_PAIRS.length; i++) {
      STATIC_EN_TO_ZH[STATIC_LOCALE_PAIRS[i][0]] = STATIC_LOCALE_PAIRS[i][1];
      STATIC_ZH_TO_EN[STATIC_LOCALE_PAIRS[i][1]] = STATIC_LOCALE_PAIRS[i][0];
    }
  })();

  var CAT_HUE = {
    system: 'var(--hue-system)',
    tool: 'var(--hue-tool)',
    skill: 'var(--hue-skill)',
    file: 'var(--hue-file)',
    tool_call: 'var(--hue-tool_call)',
    tool_result: 'var(--hue-tool_result)',
    message: 'var(--hue-message)'
  };

  var INITIAL_PREVIEW_CHARS = 32768;
  var SVG_NS = 'http://www.w3.org/2000/svg';

  var state = {
    report: null,
    lang: 'en',
    theme: 'dark',
    layout: 'treemap',
    colorMode: 'category',
    zoomCategory: null,
    hoverCategory: null,
    search: '',
    selectedId: null,
    hoveredId: null,
    highlightIds: new Set(),
    inspTab: 'payload',
    lowerTab: 'insights',
    wrapCode: true,
    prettyJson: false,
    expandedContentIds: new Set(),
    sortKey: 'tokens',
    sortDir: 'desc',
    diagIndex: Object.create(null),
    maxItemTokens: 1,
    visibleOrderedIds: []
  };

  var domIndex = {
    blocksById: new Map(),
    ribbonById: new Map(),
    rowsById: new Map(),
    regionsByCat: new Map()
  };

  var refs = {
    stage: null,
    ribbonTrack: null,
    zoomBar: null,
    inspector: null,
    lowerBody: null,
    searchInput: null
  };

  var appEl = document.getElementById('spolia-app');
  var tooltipEl = document.getElementById('spolia-tooltip');
  var fileInputEl = document.getElementById('spolia-file-input');
  var dropEl = document.getElementById('spolia-drop-overlay');
  var resizeObs = null;

  function t(k) {
    return (I18N[state.lang] && I18N[state.lang][k]) || I18N.en[k] || k;
  }

  function categoryLabel(cat, fallback) {
    var key = 'cat_' + cat;
    if (I18N[state.lang] && I18N[state.lang][key]) return I18N[state.lang][key];
    return fallback || cat || '';
  }

  function translateBuiltinText(raw, item) {
    if (typeof raw !== 'string' || !raw) return raw || '';
    var toZh = state.lang === 'zh-CN';
    if (toZh) {
      if (raw === 'Skill' || raw === 'Skills') return '技能';
      if (STATIC_EN_TO_ZH[raw]) return STATIC_EN_TO_ZH[raw];
      var mSys = /^System Prompt #(\d+)$/.exec(raw);
      if (mSys) return '系统提示词 #' + mSys[1];
      var mMsg = /^Message #(\d+) · (.+)$/.exec(raw);
      if (mMsg) return '消息 #' + mMsg[1] + ' · ' + mMsg[2];
      var mTc = /^Tool Call · (.+)$/.exec(raw);
      if (mTc) return '工具调用 · ' + mTc[1];
      var mEv = /^Event · (.+)$/.exec(raw);
      if (mEv) return '事件 · ' + mEv[1];
      var mMerged = /^(.+) ~ (.+) \((\d+) occurrences\)$/.exec(raw);
      if (mMerged) return mMerged[1] + ' ~ ' + mMerged[2] + '（共 ' + mMerged[3] + ' 处）';
      var mCap = /^Capability '(.+)' is not supported for context analysis$/.exec(raw);
      if (mCap) return '当前能力类型（' + mCap[1] + '）暂不支持上下文分析';
      return raw;
    }
    if (raw === '技能') {
      return item && (item.badge === 'skills' || item.rule_id) ? 'Skills' : 'Skill';
    }
    if (STATIC_ZH_TO_EN[raw]) return STATIC_ZH_TO_EN[raw];
    var zSys = /^系统提示词 #(\d+)$/.exec(raw);
    if (zSys) return 'System Prompt #' + zSys[1];
    var zMsg = /^消息 #(\d+) · (.+)$/.exec(raw);
    if (zMsg) return 'Message #' + zMsg[1] + ' · ' + zMsg[2];
    var zTc = /^工具调用 · (.+)$/.exec(raw);
    if (zTc) return 'Tool Call · ' + zTc[1];
    var zEv = /^事件 · (.+)$/.exec(raw);
    if (zEv) return 'Event · ' + zEv[1];
    var zMerged = /^(.+) ~ (.+)（共 (\d+) 处）$/.exec(raw);
    if (zMerged) return zMerged[1] + ' ~ ' + zMerged[2] + ' (' + zMerged[3] + ' occurrences)';
    var zCap = /^当前能力类型（(.+)）暂不支持上下文分析$/.exec(raw);
    if (zCap) return "Capability '" + zCap[1] + "' is not supported for context analysis";
    return raw;
  }

  function displayTitle(item) {
    return translateBuiltinText(item && item.title, item) || (item && item.id) || '';
  }

  function displaySubtitle(item) {
    return item && item.subtitle ? translateBuiltinText(item.subtitle, item) : '';
  }

  function displayUnsupportedReason(reason) {
    return reason ? translateBuiltinText(reason, null) : '';
  }

  function el(tag, cls, text) {
    var node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function svgIcon(paths, size) {
    var s = size || 14;
    var svg = document.createElementNS(SVG_NS, 'svg');
    svg.setAttribute('width', String(s));
    svg.setAttribute('height', String(s));
    svg.setAttribute('viewBox', '0 0 16 16');
    svg.setAttribute('fill', 'none');
    svg.setAttribute('stroke', 'currentColor');
    svg.setAttribute('stroke-width', '1.5');
    svg.setAttribute('stroke-linecap', 'round');
    svg.setAttribute('stroke-linejoin', 'round');
    svg.setAttribute('aria-hidden', 'true');
    for (var i = 0; i < paths.length; i++) {
      var p = document.createElementNS(SVG_NS, 'path');
      p.setAttribute('d', paths[i]);
      svg.appendChild(p);
    }
    return svg;
  }

  function modalityIconSvg(kind) {
    if (kind === 'image') {
      return svgIcon(['M2.5 3.5h11a1 1 0 0 1 1 1v7a1 1 0 0 1-1 1h-11a1 1 0 0 1-1-1v-7a1 1 0 0 1 1-1z', 'M5.5 6.8a1 1 0 1 0 0-.01', 'M2.5 11.2l3.2-3 2.4 2.2 2.2-2.4 3.2 3.2'], 11);
    }
    if (kind === 'audio') {
      return svgIcon(['M3 6.5v3', 'M6 4v8', 'M9 2.5v11', 'M12 5v6', 'M14 7v2'], 11);
    }
    if (kind === 'video') {
      return svgIcon(['M2 4h8.5a1 1 0 0 1 1 1v6a1 1 0 0 1-1 1H2a1 1 0 0 1-1-1V5a1 1 0 0 1 1-1z', 'M11.5 6.8L15 4.8v6.4l-3.5-2'], 11);
    }
    return svgIcon(['M4 2h5.5L13 5.5V14H4V2z', 'M9.5 2v3.5H13'], 11);
  }

  function firstSafeImageUrl(item) {
    if (!item || !Array.isArray(item.media)) return null;
    for (var i = 0; i < item.media.length; i++) {
      var m = item.media[i];
      if (m && m.type === 'image' && m.url && isSafeMediaUrl(m.url)) return m.url;
    }
    return null;
  }

  function primaryMediaType(item) {
    if (!item || !Array.isArray(item.media) || !item.media.length) return 'image';
    return item.media[0].type || 'image';
  }

  function mediaExt(mime, kind) {
    if (typeof mime === 'string') {
      if (mime.indexOf('png') !== -1) return 'png';
      if (mime.indexOf('jpeg') !== -1 || mime.indexOf('jpg') !== -1) return 'jpg';
      if (mime.indexOf('webp') !== -1) return 'webp';
      if (mime.indexOf('wav') !== -1) return 'wav';
      if (mime.indexOf('mpeg') !== -1 || mime.indexOf('mp3') !== -1) return 'mp3';
      if (mime.indexOf('pdf') !== -1) return 'pdf';
    }
    return kind === 'audio' ? 'wav' : (kind === 'document' ? 'pdf' : 'bin');
  }

  function brandSvg() {
    var svg = document.createElementNS(SVG_NS, 'svg');
    svg.setAttribute('width', '18');
    svg.setAttribute('height', '18');
    svg.setAttribute('viewBox', '0 0 18 18');
    svg.setAttribute('aria-hidden', 'true');
    var rects = [
      [1, 1, 9, 9, 'var(--hue-tool)'],
      [11, 1, 6, 9, 'var(--hue-file)'],
      [1, 11, 6, 6, 'var(--hue-system)'],
      [8, 11, 9, 6, 'var(--hue-tool_result)']
    ];
    for (var i = 0; i < rects.length; i++) {
      var r = document.createElementNS(SVG_NS, 'rect');
      r.setAttribute('x', String(rects[i][0]));
      r.setAttribute('y', String(rects[i][1]));
      r.setAttribute('width', String(rects[i][2]));
      r.setAttribute('height', String(rects[i][3]));
      r.setAttribute('rx', '1.5');
      r.setAttribute('fill', rects[i][4]);
      svg.appendChild(r);
    }
    return svg;
  }

  function fmtInt(n) {
    return typeof n === 'number' && isFinite(n) ? n.toLocaleString() : '0';
  }

  function fmtPct(v) {
    return typeof v === 'number' && isFinite(v) ? v.toFixed(1) + '%' : '0.0%';
  }

  function fmtBytes(n) {
    if (typeof n !== 'number' || !isFinite(n)) return '-';
    if (n < 1024) return n + ' B';
    if (n < 1048576) return (n / 1024).toFixed(1) + ' KiB';
    return (n / 1048576).toFixed(2) + ' MiB';
  }

  function isSafeMediaUrl(url) {
    if (typeof url !== 'string') return false;
    var u = url.trim().toLowerCase();
    return (
      u.indexOf('https://') === 0 ||
      u.indexOf('http://') === 0 ||
      u.indexOf('data:image/') === 0 ||
      u.indexOf('data:audio/') === 0 ||
      u.indexOf('data:video/') === 0 ||
      u.indexOf('data:application/pdf') === 0
    );
  }

  function detectLang(report) {
    if (document.documentElement.lang === 'zh-CN') return 'zh-CN';
    var cats = report && report.categories;
    if (Array.isArray(cats)) {
      for (var i = 0; i < cats.length; i++) {
        if (cats[i] && typeof cats[i].label === 'string' && /[\u4e00-\u9fff]/.test(cats[i].label)) {
          return 'zh-CN';
        }
      }
    }
    return 'en';
  }

  function buildDiagIndex(report) {
    var map = Object.create(null);
    function add(id, tag) {
      if (!id) return;
      if (!map[id]) map[id] = [];
      if (map[id].indexOf(tag) === -1) map[id].push(tag);
    }
    var items = (report && report.items) || [];
    for (var i = 0; i < items.length; i++) {
      if (items[i].is_error === true) add(items[i].id, 'error');
    }
    var ins = report && report.insights;
    if (!ins) return map;
    if (ins.cache) {
      if (ins.cache.prefix_break_item_id) add(ins.cache.prefix_break_item_id, 'break');
      (ins.cache.volatile_prefix_signals || []).forEach(function (v) { add(v.item_id, 'volatile'); });
    }
    if (ins.tools) {
      (ins.tools.error_streaks || []).forEach(function (s) {
        (s.item_ids || []).forEach(function (id) { add(id, 'streak'); });
      });
    }
    if (ins.redundancy) {
      (ins.redundancy.duplicate_groups || []).forEach(function (g) {
        (g.item_ids || []).forEach(function (id) { add(id, 'duplicate'); });
      });
      (ins.redundancy.low_efficiency_items || []).forEach(function (l) { add(l.item_id, 'low_density'); });
    }
    return map;
  }

  function resolveHue(item, cacheStatusOverride) {
    var cs = cacheStatusOverride || item.cache_status;
    if (state.colorMode === 'cache') {
      if (cs === 'hit') return 'var(--st-hit)';
      if (cs === 'partial') return 'var(--st-partial)';
      return 'var(--st-miss)';
    }
    if (state.colorMode === 'diagnostics') {
      var tags = state.diagIndex[item.id] || [];
      if (tags.indexOf('error') !== -1 || tags.indexOf('streak') !== -1) return 'var(--st-error)';
      if (tags.indexOf('volatile') !== -1 || tags.indexOf('break') !== -1) return 'var(--st-partial)';
      if (tags.indexOf('duplicate') !== -1) return 'var(--hue-file)';
      if (tags.indexOf('low_density') !== -1) return 'var(--hue-tool)';
      return 'var(--st-miss)';
    }
    if (item.is_error === true) return 'var(--st-error)';
    return CAT_HUE[item.category] || 'var(--hue-message)';
  }

  function applyThermalStyle(node, item, tokensOverride, cacheStatusOverride) {
    var tok = typeof tokensOverride === 'number' ? tokensOverride : (item.tokens || 0);
    var hue = resolveHue(item, cacheStatusOverride);
    var ratio = state.maxItemTokens > 0 ? tok / state.maxItemTokens : 0;
    var heat = Math.min(1, Math.max(0.12, Math.pow(Math.max(0, ratio), 0.44)));
    var bgPct = Math.round(14 + heat * 30);
    var bdPct = Math.round(30 + heat * 38);
    if (state.colorMode === 'diagnostics' && !(state.diagIndex[item.id] && state.diagIndex[item.id].length)) {
      bgPct = 10;
      bdPct = 20;
    }
    node.style.setProperty('--tile-bg', 'color-mix(in srgb, ' + hue + ' ' + bgPct + '%, var(--surface))');
    node.style.setProperty('--tile-border', 'color-mix(in srgb, ' + hue + ' ' + bdPct + '%, var(--rule))');
    node.style.setProperty('--tile-sub', 'color-mix(in srgb, ' + hue + ' 28%, var(--ink-2))');
  }

  function matchesSearch(item, q) {
    if (!q) return true;
    var hay = [
      item.id, item.category, categoryLabel(item.category, ''),
      item.title, displayTitle(item), item.subtitle, displaySubtitle(item), item.badge,
      item.rule_id, item.harness, item.origin_role, item.content_hash,
      (item.tool_call_ids || []).join(' ')
    ].filter(Boolean).join(' ').toLowerCase();
    if (hay.indexOf(q) !== -1) return true;
    return !!(item.content && item.content.length <= 262144 && item.content.toLowerCase().indexOf(q) !== -1);
  }

  function worstAspect(row, side, totalArea) {
    if (!row.length || side <= 0 || totalArea <= 0) return Infinity;
    var sum = 0;
    var maxV = 0;
    var minV = Infinity;
    for (var i = 0; i < row.length; i++) {
      var v = row[i].area;
      sum += v;
      if (v > maxV) maxV = v;
      if (v < minV) minV = v;
    }
    if (minV <= 0 || sum <= 0) return Infinity;
    var s2 = side * side;
    var sum2 = sum * sum;
    return Math.max((s2 * maxV) / sum2, sum2 / (s2 * minV));
  }

  function squarify(nodes, rect) {
    var out = [];
    if (!nodes.length || rect.w <= 0 || rect.h <= 0) return out;
    var totalWeight = 0;
    for (var i = 0; i < nodes.length; i++) totalWeight += nodes[i].weight;
    if (totalWeight <= 0) return out;
    var totalArea = rect.w * rect.h;
    var scaled = nodes.map(function (n) {
      return { data: n.data, area: (n.weight / totalWeight) * totalArea };
    });
    var x = rect.x;
    var y = rect.y;
    var w = rect.w;
    var h = rect.h;
    var idx = 0;

    function layoutRow(row) {
      var rowSum = 0;
      for (var k = 0; k < row.length; k++) rowSum += row[k].area;
      if (w >= h) {
        var rw = h > 0 ? rowSum / h : 0;
        var cy = y;
        for (var a = 0; a < row.length; a++) {
          var rh = rw > 0 ? row[a].area / rw : 0;
          out.push({ data: row[a].data, x: x, y: cy, w: rw, h: rh });
          cy += rh;
        }
        x += rw;
        w = Math.max(0, w - rw);
      } else {
        var rh2 = w > 0 ? rowSum / w : 0;
        var cx = x;
        for (var b = 0; b < row.length; b++) {
          var rw2 = rh2 > 0 ? row[b].area / rh2 : 0;
          out.push({ data: row[b].data, x: cx, y: y, w: rw2, h: rh2 });
          cx += rw2;
        }
        y += rh2;
        h = Math.max(0, h - rh2);
      }
    }

    var row = [];
    while (idx < scaled.length) {
      var side = Math.min(w, h);
      if (side <= 0) break;
      var cand = scaled[idx];
      if (!row.length) {
        row.push(cand);
        idx++;
        continue;
      }
      var nextRow = row.concat([cand]);
      if (worstAspect(nextRow, side, totalArea) <= worstAspect(row, side, totalArea)) {
        row = nextRow;
        idx++;
      } else {
        layoutRow(row);
        row = [];
      }
    }
    if (row.length) layoutRow(row);
    return out;
  }

  function registerDom(map, id, node) {
    var list = map.get(id);
    if (!list) {
      list = [];
      map.set(id, list);
    }
    list.push(node);
  }

  /* O(1) hover & selection state sync without rebuilding DOM */
  function setHoveredId(nextId) {
    if (state.hoveredId === nextId) return;
    var prev = state.hoveredId;
    state.hoveredId = nextId;
    toggleClassForId(prev, 'is-hovered', false);
    toggleClassForId(nextId, 'is-hovered', true);
  }

  function toggleClassForId(id, cls, active) {
    if (!id) return;
    [domIndex.blocksById, domIndex.ribbonById].forEach(function (map) {
      var arr = map.get(id);
      if (!arr) return;
      for (var i = 0; i < arr.length; i++) arr[i].classList.toggle(cls, active);
    });
    var row = domIndex.rowsById.get(id);
    if (row) row.classList.toggle(cls, active);
  }

  function syncInteractiveClasses() {
    var hasHL = state.highlightIds.size > 0;
    var diagOnly = state.colorMode === 'diagnostics';

    domIndex.blocksById.forEach(function (arr, id) {
      var isSel = id === state.selectedId;
      var isHL = hasHL && state.highlightIds.has(id);
      var isDim = hasHL ? !isHL : (diagOnly && !(state.diagIndex[id] && state.diagIndex[id].length));
      for (var i = 0; i < arr.length; i++) {
        arr[i].classList.toggle('is-selected', isSel);
        arr[i].classList.toggle('is-highlighted', isHL);
        arr[i].classList.toggle('is-dimmed', isDim);
      }
    });

    domIndex.ribbonById.forEach(function (arr, id) {
      var isSel = id === state.selectedId;
      var isDim = hasHL && !state.highlightIds.has(id);
      for (var i = 0; i < arr.length; i++) {
        arr[i].classList.toggle('is-selected', isSel);
        arr[i].classList.toggle('is-dimmed', isDim);
      }
    });

    domIndex.rowsById.forEach(function (row, id) {
      row.classList.toggle('is-selected', id === state.selectedId);
    });

    domIndex.regionsByCat.forEach(function (node, cat) {
      var dimmed = !!(state.hoverCategory && state.hoverCategory !== cat);
      node.classList.toggle('is-region-dimmed', dimmed);
    });
  }

  function selectItem(id, highlightIds, scrollToStage) {
    state.selectedId = id;
    if (highlightIds !== undefined) {
      state.highlightIds = new Set(highlightIds || []);
    }
    syncInteractiveClasses();
    updateInspector();
    if (scrollToStage && refs.stage) {
      refs.stage.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    }
  }

  function stepSelection(delta) {
    var ids = state.visibleOrderedIds;
    if (!ids.length) return;
    var idx = ids.indexOf(state.selectedId);
    var next = idx === -1 ? 0 : (idx + delta + ids.length) % ids.length;
    selectItem(ids[next], null, false);
  }

  function selectToolCallGroup(callId) {
    var items = (state.report && state.report.items) || [];
    var matched = [];
    for (var i = 0; i < items.length; i++) {
      if (Array.isArray(items[i].tool_call_ids) && items[i].tool_call_ids.indexOf(callId) !== -1) {
        matched.push(items[i].id);
      }
    }
    if (matched.length) {
      var nextId = matched[0];
      if (matched.length > 1 && nextId === state.selectedId) nextId = matched[1];
      selectItem(nextId, matched, false);
    }
  }

  function cacheLabel(status) {
    if (status === 'hit') return t('hit');
    if (status === 'partial') return t('partial');
    return t('miss');
  }

  function showTooltip(evt, item, spanOverride) {
    var prompt = (state.report && state.report.summary && state.report.summary.prompt_tokens) || 0;
    var tok = spanOverride ? spanOverride.tokens : item.tokens;
    var cached = spanOverride ? spanOverride.cached_tokens : item.cached_tokens;
    var status = spanOverride ? spanOverride.cache_status : item.cache_status;
    var offset = spanOverride ? spanOverride.token_offset : item.token_offset;
    var order = spanOverride ? spanOverride.order_index : item.order_index;
    var pct = prompt > 0 ? (tok / prompt) * 100 : 0;

    tooltipEl.textContent = '';
    var hd = el('div', 'tt-hd');
    var sw = el('span', 'swatch');
    sw.style.background = resolveHue(item, status);
    hd.appendChild(sw);
    hd.appendChild(el('div', 'tt-title', displayTitle(item)));
    tooltipEl.appendChild(hd);

    var ttSub = displaySubtitle(item);
    if (ttSub || item.badge) {
      tooltipEl.appendChild(el('div', 'tt-sub mono', [ttSub, item.badge].filter(Boolean).join(' / ')));
    }
    var grid = el('div', 'tt-grid');
    var rows = [
      [t('tokens'), fmtInt(tok) + ' (' + fmtPct(pct) + ')'],
      [t('cacheStat'), fmtInt(cached) + ' ' + cacheLabel(status)],
      [t('coord'), '@' + fmtInt(offset) + ' #' + order],
      [t('hash'), (spanOverride ? spanOverride.content_hash : item.content_hash) || '-']
    ];
    if (!spanOverride && item.media_tokens > 0) {
      rows.splice(1, 0, [t('textMediaSplit'), fmtInt(item.text_tokens) + ' / ' + fmtInt(item.media_tokens)]);
    }
    if (state.diagIndex[item.id] && state.diagIndex[item.id].length) {
      rows.push([t('colorDiag'), state.diagIndex[item.id].join(', ')]);
    }
    for (var i = 0; i < rows.length; i++) {
      grid.appendChild(el('span', 'tt-k', rows[i][0]));
      grid.appendChild(el('span', 'tt-v', rows[i][1]));
    }
    tooltipEl.appendChild(grid);
    tooltipEl.classList.add('visible');
    tooltipEl.setAttribute('aria-hidden', 'false');
    moveTooltip(evt);
  }

  function moveTooltip(evt) {
    if (!evt || !tooltipEl.classList.contains('visible')) return;
    var pad = 14;
    var rect = tooltipEl.getBoundingClientRect();
    var left = evt.clientX + pad;
    var top = evt.clientY + pad;
    if (left + rect.width > window.innerWidth - 10) left = Math.max(10, evt.clientX - rect.width - pad);
    if (top + rect.height > window.innerHeight - 10) top = Math.max(10, evt.clientY - rect.height - pad);
    tooltipEl.style.left = left + 'px';
    tooltipEl.style.top = top + 'px';
  }

  function hideTooltip() {
    tooltipEl.classList.remove('visible');
    tooltipEl.setAttribute('aria-hidden', 'true');
  }

  function bindInteractiveItem(node, item, spanOverride) {
    node.addEventListener('mouseenter', function (evt) {
      setHoveredId(item.id);
      showTooltip(evt, item, spanOverride);
    });
    node.addEventListener('mousemove', moveTooltip);
    node.addEventListener('mouseleave', function () {
      setHoveredId(null);
      hideTooltip();
    });
    node.addEventListener('click', function () {
      hideTooltip();
      selectItem(item.id, null, false);
    });
    node.addEventListener('keydown', function (evt) {
      if (evt.key === 'Enter' || evt.key === ' ') {
        evt.preventDefault();
        hideTooltip();
        selectItem(item.id, null, false);
      }
    });
  }

  function renderHeader(report) {
    var hd = el('header', 'wb-header');
    var left = el('div', 'hd-left');

    var brand = el('div', 'brand');
    brand.appendChild(brandSvg());
    brand.appendChild(el('span', null, 'spolia'));
    left.appendChild(brand);
    left.appendChild(el('span', 'hd-sep'));

    var meta = report.meta || {};
    var idWrap = el('div', 'identity-line');
    idWrap.appendChild(el('span', 'model-name', meta.model_name || 'unknown'));
    if (meta.request_id) idWrap.appendChild(el('span', 'req-id mono', meta.request_id));
    left.appendChild(idWrap);

    var s = report.summary || {};
    var metrics = el('div', 'hd-metrics');
    function addStat(k, v, cls) {
      var st = el('div', 'hd-stat');
      st.appendChild(el('span', 'hd-stat-k', k));
      st.appendChild(el('span', 'hd-stat-v mono' + (cls ? ' ' + cls : ''), v));
      metrics.appendChild(st);
    }

    addStat(t('promptTok'), fmtInt(s.prompt_tokens || 0), '');
    var hitPct = typeof s.cache_hit_rate === 'number' ? ' (' + s.cache_hit_rate.toFixed(1) + '%)' : '';
    addStat(t('cached'), fmtInt(s.cache_read_tokens || 0) + hitPct, s.cache_read_tokens > 0 ? 'hit' : '');
    addStat(t('newIn'), fmtInt(s.new_input_tokens || 0), '');
    var mediaTotal = 0;
    if (s.multimodal_tokens) {
      Object.keys(s.multimodal_tokens).forEach(function (mk) { mediaTotal += s.multimodal_tokens[mk] || 0; });
    }
    if (mediaTotal <= 0) {
      (report.items || []).forEach(function (it) { mediaTotal += it.media_tokens || 0; });
    }
    if (mediaTotal > 0) addStat(t('mediaTok'), fmtInt(mediaTotal), '');
    if (typeof s.completion_tokens === 'number') addStat(t('completion'), fmtInt(s.completion_tokens), '');
    if (meta.context_window && typeof s.window_usage_rate === 'number') {
      var hcls = s.health_status === 'critical' ? 'err' : (s.health_status === 'warning' ? 'warn' : '');
      addStat(t('winUsed'), s.window_usage_rate.toFixed(1) + '% / ' + fmtInt(meta.context_window), hcls);
    }
    left.appendChild(metrics);

    var actions = el('div', 'hd-actions');
    var loadBtn = el('button', 'btn');
    loadBtn.type = 'button';
    loadBtn.appendChild(svgIcon(['M8 10V2', 'M4.5 5.5L8 2l3.5 3.5', 'M2.5 11.5V13a1 1 0 0 0 1 1h9a1 1 0 0 0 1-1v-1.5'], 13));
    loadBtn.appendChild(el('span', null, t('loadJson')));
    loadBtn.addEventListener('click', function () { fileInputEl.click(); });
    actions.appendChild(loadBtn);

    var expBtn = el('button', 'btn');
    expBtn.type = 'button';
    expBtn.appendChild(svgIcon(['M8 2v8', 'M4.5 6.5L8 10l3.5-3.5', 'M2.5 11.5V13a1 1 0 0 0 1 1h9a1 1 0 0 0 1-1v-1.5'], 13));
    expBtn.appendChild(el('span', null, t('exportJson')));
    expBtn.addEventListener('click', function () {
      var blob = new Blob([JSON.stringify(report, null, 2)], { type: 'application/json' });
      var url = URL.createObjectURL(blob);
      var a = document.createElement('a');
      a.href = url;
      a.download = (meta.request_id ? 'spolia-' + meta.request_id.replace(/[^a-zA-Z0-9._-]/g, '_') : 'spolia-report') + '.json';
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      setTimeout(function () { URL.revokeObjectURL(url); }, 1000);
    });
    actions.appendChild(expBtn);

    var langBtn = el('button', 'btn', state.lang === 'zh-CN' ? 'EN' : '中文');
    langBtn.type = 'button';
    langBtn.addEventListener('click', function () {
      state.lang = state.lang === 'zh-CN' ? 'en' : 'zh-CN';
      document.documentElement.lang = state.lang;
      mountWorkbench();
    });
    actions.appendChild(langBtn);

    var themeBtn = el('button', 'btn');
    themeBtn.type = 'button';
    themeBtn.appendChild(svgIcon(state.theme === 'dark'
      ? ['M8 3v1', 'M8 12v1', 'M3 8h1', 'M12 8h1', 'M4.5 4.5l.7.7', 'M10.8 10.8l.7.7', 'M11.5 4.5l-.7.7', 'M5.2 10.8l-.7.7', 'M8 5.5a2.5 2.5 0 1 0 0 5 2.5 2.5 0 0 0 0-5z']
      : ['M12.5 9.8A5.2 5.2 0 0 1 6.2 3.5a5.5 5.5 0 1 0 6.3 6.3z'], 13));
    themeBtn.appendChild(el('span', null, state.theme === 'dark' ? t('themeLight') : t('themeDark')));
    themeBtn.addEventListener('click', function () {
      state.theme = state.theme === 'dark' ? 'light' : 'dark';
      document.documentElement.setAttribute('data-theme', state.theme);
      mountWorkbench();
    });
    actions.appendChild(themeBtn);

    hd.appendChild(left);
    hd.appendChild(actions);
    return hd;
  }

  function renderControls(report) {
    var wrap = el('div', 'wb-controls');
    var left = el('div', 'ctrl-left');

    var layoutSeg = el('div', 'seg');
    [['treemap', t('treemap')], ['wafer', t('wafer')]].forEach(function (pair) {
      var b = el('button', 'seg-btn' + (state.layout === pair[0] ? ' active' : ''), pair[1]);
      b.type = 'button';
      b.addEventListener('click', function () {
        if (state.layout === pair[0]) return;
        state.layout = pair[0];
        mountWorkbench();
      });
      layoutSeg.appendChild(b);
    });
    left.appendChild(layoutSeg);

    var colorSeg = el('div', 'seg');
    [
      ['category', t('colorRegion')],
      ['cache', t('colorCache')],
      ['diagnostics', t('colorDiag')]
    ].forEach(function (pair) {
      var b = el('button', 'seg-btn' + (state.colorMode === pair[0] ? ' active' : ''), pair[1]);
      b.type = 'button';
      b.addEventListener('click', function () {
        if (state.colorMode === pair[0]) return;
        state.colorMode = pair[0];
        mountWorkbench();
      });
      colorSeg.appendChild(b);
    });
    left.appendChild(colorSeg);

    var right = el('div', 'ctrl-right');
    var meta = report.meta || {};
    if (meta.protocol) right.appendChild(el('span', 'hd-stat-k mono ctrl-meta', meta.protocol));
    if (meta.counting_mode) {
      var cm = meta.counting_mode + (typeof meta.calibration_factor === 'number' ? ' x' + meta.calibration_factor : '');
      right.appendChild(el('span', 'hd-stat-k mono ctrl-meta', cm));
    }

    var sw = el('div', 'search-wrap');
    var ico = el('span', 'search-ico');
    ico.appendChild(svgIcon(['M7 11.5a4.5 4.5 0 1 0 0-9 4.5 4.5 0 0 0 0 9z', 'M10.5 10.5L14 14'], 12));
    sw.appendChild(ico);
    var inp = el('input', 'search-box');
    inp.type = 'search';
    inp.value = state.search;
    inp.placeholder = t('filterPlaceholder');
    inp.addEventListener('input', function (evt) {
      state.search = evt.target.value;
      updateVisualViews();
    });
    sw.appendChild(inp);
    sw.appendChild(el('span', 'search-kbd', '/'));
    refs.searchInput = inp;
    right.appendChild(sw);

    wrap.appendChild(left);
    wrap.appendChild(right);
    return wrap;
  }

  function renderFilterStrip(report) {
    var strip = el('div', 'filter-strip');
    var allBtn = el('button', 'filter-pill' + (!state.zoomCategory ? ' active' : ''), t('allRegions'));
    allBtn.type = 'button';
    allBtn.addEventListener('click', function () {
      state.zoomCategory = null;
      state.highlightIds = new Set();
      mountWorkbench();
    });
    strip.appendChild(allBtn);

    (report.categories || []).forEach(function (c) {
      if (!c.item_count && !c.tokens) return;
      var btn = el('button', 'filter-pill' + (state.zoomCategory === c.category ? ' active' : ''));
      btn.type = 'button';
      var sw = el('span', 'swatch');
      sw.style.background = CAT_HUE[c.category] || 'var(--hue-message)';
      btn.appendChild(sw);
      btn.appendChild(el('span', null, categoryLabel(c.category, c.label)));
      btn.appendChild(el('span', 'pill-pct mono', fmtPct(c.ratio)));
      btn.addEventListener('mouseenter', function () {
        if (!state.zoomCategory) {
          state.hoverCategory = c.category;
          syncInteractiveClasses();
        }
      });
      btn.addEventListener('mouseleave', function () {
        state.hoverCategory = null;
        syncInteractiveClasses();
      });
      btn.addEventListener('click', function () {
        state.zoomCategory = state.zoomCategory === c.category ? null : c.category;
        mountWorkbench();
      });
      strip.appendChild(btn);
    });
    return strip;
  }

  function renderRibbonTrack(report) {
    var track = refs.ribbonTrack;
    if (!track) return;
    track.textContent = '';
    domIndex.ribbonById.clear();

    var prompt = (report.summary && report.summary.prompt_tokens) || 0;
    if (prompt <= 0) return;

    var slices = [];
    var items = report.items || [];
    for (var i = 0; i < items.length; i++) {
      var it = items[i];
      if (Array.isArray(it.spans) && it.spans.length) {
        for (var j = 0; j < it.spans.length; j++) {
          slices.push({ item: it, span: it.spans[j], order: it.spans[j].order_index, offset: it.spans[j].token_offset, tok: it.spans[j].tokens });
        }
      } else {
        slices.push({ item: it, span: null, order: it.order_index, offset: it.token_offset, tok: it.tokens });
      }
    }
    slices.sort(function (a, b) { return a.order - b.order || a.offset - b.offset; });

    for (var s = 0; s < slices.length; s++) {
      var sl = slices[s];
      var seg = el('div', 'rib-seg');
      seg.tabIndex = 0;
      seg.setAttribute('role', 'button');
      seg.style.flexGrow = String(Math.max(1, sl.tok));
      seg.style.flexBasis = '0';
      seg.style.background = resolveHue(sl.item, sl.span ? sl.span.cache_status : sl.item.cache_status);
      bindInteractiveItem(seg, sl.item, sl.span);
      registerDom(domIndex.ribbonById, sl.item.id, seg);
      track.appendChild(seg);
    }

    var insCache = report.insights && report.insights.cache;
    var breakOffset = insCache && typeof insCache.prefix_break_token_offset === 'number'
      ? insCache.prefix_break_token_offset
      : (report.summary.cache_read_tokens > 0 && report.summary.cache_read_tokens < prompt ? report.summary.cache_read_tokens : null);

    if (breakOffset !== null && breakOffset > 0 && breakOffset < prompt) {
      var pct = Math.max(2, Math.min(98, (breakOffset / prompt) * 100));
      var hz = el('div', 'rib-horizon');
      hz.style.left = pct.toFixed(2) + '%';
      hz.appendChild(el('span', 'rib-horizon-tag mono', t('cacheHorizon') + ' @' + fmtInt(breakOffset)));
      track.appendChild(hz);
    }
  }

  function renderHeatmapCanvas(report) {
    var stage = refs.stage;
    if (!stage) return;
    stage.textContent = '';
    domIndex.blocksById.clear();
    domIndex.regionsByCat.clear();

    var items = report.items || [];
    var prompt = (report.summary && report.summary.prompt_tokens) || 0;
    var q = state.search.trim().toLowerCase();

    if (!items.length || prompt <= 0) {
      stage.classList.remove('wafer-mode');
      stage.appendChild(el('div', 'empty-box', displayUnsupportedReason(report.unsupported_reason) || t('noMatch')));
      state.visibleOrderedIds = [];
      return;
    }

    var visible = items.filter(function (it) {
      if (state.zoomCategory && it.category !== state.zoomCategory) return false;
      return matchesSearch(it, q);
    });

    if (!visible.length) {
      stage.classList.remove('wafer-mode');
      stage.appendChild(el('div', 'empty-box', t('noMatch')));
      state.visibleOrderedIds = [];
      return;
    }

    state.visibleOrderedIds = visible
      .slice()
      .sort(function (a, b) {
        return state.layout === 'wafer' ? (a.order_index - b.order_index) : (b.tokens - a.tokens);
      })
      .map(function (it) { return it.id; });

    if (refs.zoomBar) {
      refs.zoomBar.style.display = state.zoomCategory ? 'flex' : 'none';
    }

    if (state.layout === 'wafer') {
      stage.classList.add('wafer-mode');
      stage.style.height = 'auto';
      renderTurnLanedWafer(stage, report, visible);
      syncInteractiveClasses();
      return;
    }

    stage.classList.remove('wafer-mode');
    stage.style.height = '';
    var rectW = Math.max(280, stage.clientWidth || 960);
    var rectH = Math.max(400, stage.clientHeight || Math.round(rectW * 0.56));

    var catLabelMap = Object.create(null);
    (report.categories || []).forEach(function (c) { catLabelMap[c.category] = c.label; });

    var byCat = Object.create(null);
    visible.forEach(function (it) {
      if (!byCat[it.category]) byCat[it.category] = [];
      byCat[it.category].push(it);
    });

    var regions = Object.keys(byCat).map(function (cat) {
      var list = byCat[cat];
      var tok = list.reduce(function (acc, it) { return acc + (it.tokens || 0); }, 0);
      return { cat: cat, list: list, tokens: tok };
    });
    regions.sort(function (a, b) { return b.tokens - a.tokens; });

    var totalVisTok = regions.reduce(function (acc, r) { return acc + r.tokens; }, 0);
    var regionInputs = regions.map(function (rn) {
      return { data: rn, weight: Math.max(rn.tokens, totalVisTok * 0.014, 1) };
    });

    var regGap = 4;
    var placedRegions = squarify(regionInputs, { x: regGap, y: regGap, w: rectW - regGap * 2, h: rectH - regGap * 2 });

    for (var pr = 0; pr < placedRegions.length; pr++) {
      var reg = placedRegions[pr];
      var rdata = reg.data;
      var rw = Math.max(0, reg.w - regGap);
      var rh = Math.max(0, reg.h - regGap);
      if (rw < 22 || rh < 24) continue;

      var group = el('div', 'reg-group');
      group.style.left = Math.round(reg.x) + 'px';
      group.style.top = Math.round(reg.y) + 'px';
      group.style.width = Math.round(rw) + 'px';
      group.style.height = Math.round(rh) + 'px';
      domIndex.regionsByCat.set(rdata.cat, group);

      var showHead = rh >= 48 && rw >= 88;
      var headH = showHead ? 22 : 0;
      if (showHead) {
        var rhd = el('button', 'reg-head');
        rhd.type = 'button';
        var hl = el('span', 'reg-head-l');
        var sw = el('span', 'swatch');
        sw.style.background = CAT_HUE[rdata.cat] || 'var(--hue-message)';
        hl.appendChild(sw);
        hl.appendChild(el('span', null, categoryLabel(rdata.cat, catLabelMap[rdata.cat])));
        rhd.appendChild(hl);
        if (rw >= 150) {
          var rpct = prompt > 0 ? (rdata.tokens / prompt) * 100 : 0;
          rhd.appendChild(el('span', 'reg-head-r mono', fmtInt(rdata.tokens) + '  ' + fmtPct(rpct)));
        }
        (function (catKey) {
          rhd.addEventListener('click', function () {
            state.zoomCategory = state.zoomCategory === catKey ? null : catKey;
            mountWorkbench();
          });
        })(rdata.cat);
        group.appendChild(rhd);
      }

      var canvas = el('div', 'reg-canvas');
      var innerW = rw;
      var innerH = Math.max(0, rh - headH);
      var sorted = rdata.list.slice().sort(function (a, b) { return (b.tokens || 0) - (a.tokens || 0); });

      var maxVis = Math.max(6, Math.min(sorted.length, Math.floor((innerW * innerH) / 560)));
      var displayList = sorted;
      var cluster = null;
      if (!state.zoomCategory && sorted.length > maxVis && maxVis < sorted.length - 1) {
        displayList = sorted.slice(0, maxVis - 1);
        var rest = sorted.slice(maxVis - 1);
        cluster = {
          count: rest.length,
          tokens: rest.reduce(function (a, x) { return a + (x.tokens || 0); }, 0),
          cat: rdata.cat
        };
      }

      var blockInputs = displayList.map(function (it) {
        return { data: { kind: 'item', item: it }, weight: Math.max(it.tokens || 0, rdata.tokens * 0.002, 1) };
      });
      if (cluster) {
        blockInputs.push({ data: { kind: 'cluster', cluster: cluster }, weight: Math.max(cluster.tokens, rdata.tokens * 0.015, 1) });
      }

      var placed = squarify(blockInputs, { x: 2, y: 2, w: Math.max(0, innerW - 2), h: Math.max(0, innerH - 2) });
      for (var pb = 0; pb < placed.length; pb++) {
        var b = placed[pb];
        var bw = Math.max(0, b.w - 2);
        var bh = Math.max(0, b.h - 2);
        if (bw < 4 || bh < 4) continue;

        if (b.data.kind === 'cluster') {
          var cl = b.data.cluster;
          var clEl = el('div', 'hm-tile hm-cluster');
          clEl.tabIndex = 0;
          clEl.setAttribute('role', 'button');
          clEl.style.left = b.x.toFixed(1) + 'px';
          clEl.style.top = b.y.toFixed(1) + 'px';
          clEl.style.width = bw.toFixed(1) + 'px';
          clEl.style.height = bh.toFixed(1) + 'px';
          if (bw >= 54 && bh >= 22) clEl.appendChild(el('div', 'tile-title mono', '+' + cl.count + ' ' + t('clusterMore')));
          if (bw >= 68 && bh >= 38) clEl.appendChild(el('div', 'tile-sub mono', fmtInt(cl.tokens)));
          (function (catKey) {
            clEl.addEventListener('click', function () {
              state.zoomCategory = catKey;
              mountWorkbench();
            });
          })(cl.cat);
          canvas.appendChild(clEl);
          continue;
        }

        var item = b.data.item;
        var titleTxt = displayTitle(item);
        var subTxt = displaySubtitle(item);
        var isHero = bw >= 175 && bh >= 105;
        var tile = el('div', 'hm-tile' + (isHero ? ' is-hero' : '') + (item.is_error === true ? ' is-err' : ''));
        tile.tabIndex = 0;
        tile.setAttribute('role', 'button');
        tile.setAttribute('aria-label', titleTxt + ', ' + fmtInt(item.tokens) + ' tokens');
        tile.style.left = b.x.toFixed(1) + 'px';
        tile.style.top = b.y.toFixed(1) + 'px';
        tile.style.width = bw.toFixed(1) + 'px';
        tile.style.height = bh.toFixed(1) + 'px';
        applyThermalStyle(tile, item);

        if (bw >= 58 && bh >= 26) {
          var thumbUrl = bw >= 136 && bh >= 82 ? firstSafeImageUrl(item) : null;
          var top = el('div', thumbUrl ? 'tile-top has-thumb' : 'tile-top');
          var topText = thumbUrl ? el('div', 'tile-top-text') : top;
          topText.appendChild(el('div', 'tile-title', titleTxt));
          if (bw >= 115 && bh >= 58 && (subTxt || item.badge)) {
            topText.appendChild(el('div', 'tile-sub', subTxt || item.badge));
          }
          if (thumbUrl) {
            top.appendChild(topText);
            var thumb = document.createElement('img');
            thumb.className = 'tile-thumb';
            thumb.src = thumbUrl;
            thumb.alt = '';
            top.appendChild(thumb);
          }
          tile.appendChild(top);

          if (bh >= 40) {
            var foot = el('div', 'tile-foot');
            var leftNum = el('div');
            leftNum.appendChild(el('span', 'tile-tok', fmtInt(item.tokens)));
            if (bw >= 112 && prompt > 0) {
              leftNum.appendChild(el('span', 'tile-pct', fmtPct((item.tokens / prompt) * 100)));
            }
            foot.appendChild(leftNum);

            var badges = el('div', 'tile-badges');
            var hasMed = item.media_tokens > 0 || (Array.isArray(item.media) && item.media.length > 0);
            if (hasMed && bw >= 104) {
              var mBadge = el('span', 'tile-badge media mono');
              mBadge.appendChild(modalityIconSvg(primaryMediaType(item)));
              mBadge.appendChild(document.createTextNode(item.media_tokens > 0 ? fmtInt(item.media_tokens) : String(item.media.length)));
              badges.appendChild(mBadge);
            }
            if (bw >= 92) {
              if (item.is_error === true) {
                badges.appendChild(el('span', 'tile-badge err', t('err')));
              } else if (item.cache_status === 'hit') {
                badges.appendChild(el('span', 'tile-badge hit', t('hit')));
              } else if (item.cache_status === 'partial') {
                badges.appendChild(el('span', 'tile-badge partial', t('partial')));
              }
            }
            if (badges.childNodes.length) foot.appendChild(badges);
            tile.appendChild(foot);
          }
        }

        bindInteractiveItem(tile, item, null);
        registerDom(domIndex.blocksById, item.id, tile);
        canvas.appendChild(tile);
      }

      group.appendChild(canvas);
      stage.appendChild(group);
    }

    syncInteractiveClasses();
  }

  function renderTurnLanedWafer(stage, report, visibleItems) {
    var entries = [];
    visibleItems.forEach(function (it) {
      if (Array.isArray(it.spans) && it.spans.length) {
        it.spans.forEach(function (sp) {
          entries.push({ item: it, span: sp, order: sp.order_index, offset: sp.token_offset, tok: sp.tokens });
        });
      } else {
        entries.push({ item: it, span: null, order: it.order_index, offset: it.token_offset, tok: it.tokens });
      }
    });
    entries.sort(function (a, b) { return a.order - b.order || a.offset - b.offset; });

    var turns = (report.insights && report.insights.conversation && report.insights.conversation.turns) || [];
    var lanes = [];
    if (turns.length) {
      var firstStart = turns[0].start_order;
      var prefixEntries = entries.filter(function (e) { return e.order < firstStart; });
      if (prefixEntries.length) lanes.push({ label: t('lanePrefix'), entries: prefixEntries });
      turns.forEach(function (turn) {
        var tEntries = entries.filter(function (e) { return e.order >= turn.start_order && e.order <= turn.end_order; });
        if (tEntries.length) {
          lanes.push({ label: t('laneTurn') + ' #' + turn.turn_index, entries: tEntries, meta: '+' + fmtInt(turn.tokens) + ' tok' });
        }
      });
      var lastEnd = turns[turns.length - 1].end_order;
      var tailEntries = entries.filter(function (e) { return e.order > lastEnd; });
      if (tailEntries.length) lanes.push({ label: t('laneTurn') + ' +', entries: tailEntries });
    }
    if (!lanes.length) lanes.push({ label: t('ribbonLabel'), entries: entries });

    var insCache = report.insights && report.insights.cache;
    var breakOffset = insCache && typeof insCache.prefix_break_token_offset === 'number' ? insCache.prefix_break_token_offset : null;
    var bpByOrder = Object.create(null);
    if (insCache && Array.isArray(insCache.explicit_breakpoints)) {
      insCache.explicit_breakpoints.forEach(function (bp) { bpByOrder[bp.order_index] = bp; });
    }

    var wrap = el('div', 'wafer-lanes');
    var breakShown = false;

    lanes.forEach(function (lane) {
      var laneEl = el('div', 'wafer-lane');
      var lhd = el('div', 'lane-head');
      lhd.appendChild(el('span', null, lane.label));
      var sumTok = lane.entries.reduce(function (a, x) { return a + (x.tok || 0); }, 0);
      lhd.appendChild(el('span', 'mono', lane.meta || (fmtInt(sumTok) + ' tok')));
      laneEl.appendChild(lhd);

      var bricks = el('div', 'lane-bricks');
      lane.entries.forEach(function (ent) {
        var status = ent.span ? ent.span.cache_status : ent.item.cache_status;
        if (breakOffset !== null && !breakShown && ent.offset >= breakOffset) {
          breakShown = true;
          bricks.appendChild(el('div', 'w-marker break mono', t('cacheHorizon') + ' @' + fmtInt(breakOffset)));
        }

        var w = Math.max(58, Math.min(280, Math.round(44 + Math.sqrt(Math.max(ent.tok, 1)) * 3.6)));
        var isErr = ent.item.is_error === true || (ent.span && ent.span.is_error === true);
        var br = el('div', 'w-brick' + (isErr ? ' is-err' : ''));
        br.tabIndex = 0;
        br.setAttribute('role', 'button');
        br.style.width = w + 'px';
        applyThermalStyle(br, ent.item, ent.tok, status);

        br.appendChild(el('div', 'tile-title', displayTitle(ent.item)));
        var foot = el('div', 'tile-foot');
        foot.appendChild(el('span', 'tile-tok', '#' + ent.order + ' ' + fmtInt(ent.tok)));
        if (w >= 112) {
          var wBadges = el('div', 'tile-badges');
          if (Array.isArray(ent.item.media) && ent.item.media.length && w >= 145) {
            var wm = el('span', 'tile-badge media');
            wm.appendChild(modalityIconSvg(primaryMediaType(ent.item)));
            wBadges.appendChild(wm);
          }
          var bcls = isErr ? 'err' : (status === 'hit' ? 'hit' : (status === 'partial' ? 'partial' : ''));
          wBadges.appendChild(el('span', 'tile-badge ' + bcls, isErr ? t('err') : cacheLabel(status)));
          foot.appendChild(wBadges);
        }
        br.appendChild(foot);
        bindInteractiveItem(br, ent.item, ent.span);
        registerDom(domIndex.blocksById, ent.item.id, br);
        bricks.appendChild(br);

        if (bpByOrder[ent.order]) {
          var bpo = bpByOrder[ent.order];
          bricks.appendChild(el('div', 'w-marker bp mono', 'BP #' + bpo.breakpoint_index + (bpo.ttl ? ' ' + bpo.ttl : '')));
        }
      });

      laneEl.appendChild(bricks);
      wrap.appendChild(laneEl);
    });

    stage.appendChild(wrap);
  }

  function formatDisplayContent(raw) {
    if (!state.prettyJson) return raw;
    var trimmed = raw.trim();
    if ((trimmed[0] === '{' || trimmed[0] === '[')) {
      try {
        return JSON.stringify(JSON.parse(trimmed), null, 2);
      } catch (_e) {
        return raw;
      }
    }
    return raw;
  }

  function renderCodeViewer(text) {
    var pre = el('div', 'code-viewer' + (state.wrapCode ? ' wrap' : ''));
    var lines = text.split('\n');
    var maxLines = Math.min(lines.length, 2500);
    var frag = document.createDocumentFragment();
    for (var i = 0; i < maxLines; i++) {
      var row = el('div', 'code-line');
      row.appendChild(el('span', 'code-ln', String(i + 1)));
      row.appendChild(el('span', 'code-txt', lines[i] || ' '));
      frag.appendChild(row);
    }
    if (lines.length > maxLines) {
      var more = el('div', 'code-line');
      more.appendChild(el('span', 'code-ln', '...'));
      more.appendChild(el('span', 'code-txt', '(+' + fmtInt(lines.length - maxLines) + ' lines)'));
      frag.appendChild(more);
    }
    pre.appendChild(frag);
    return pre;
  }

  function updateInspector() {
    var aside = refs.inspector;
    if (!aside || !state.report) return;
    aside.textContent = '';

    var items = state.report.items || [];
    var item = null;
    for (var i = 0; i < items.length; i++) {
      if (items[i].id === state.selectedId) {
        item = items[i];
        break;
      }
    }
    if (!item && items.length) {
      item = items[0];
      state.selectedId = item.id;
    }
    if (!item) {
      aside.appendChild(el('div', 'empty-box', t('selectHint')));
      return;
    }

    var prompt = (state.report.summary && state.report.summary.prompt_tokens) || 0;
    var pct = prompt > 0 ? (item.tokens / prompt) * 100 : 0;

    var hd = el('div', 'insp-header');
    var topRow = el('div', 'insp-top-row');

    var catTag = el('div', 'insp-cat-tag');
    var sw = el('span', 'swatch');
    sw.style.background = CAT_HUE[item.category] || 'var(--hue-message)';
    catTag.appendChild(sw);
    catTag.appendChild(el('span', null, categoryLabel(item.category, item.category)));
    catTag.appendChild(el('span', 'mono', item.id));
    if (item.is_error === true) catTag.appendChild(el('span', 'tile-badge err', t('err')));
    topRow.appendChild(catTag);

    var stepper = el('div', 'insp-stepper');
    var prevBtn = el('button', 'btn btn-ghost btn-icon');
    prevBtn.type = 'button';
    prevBtn.title = 'Previous (k)';
    prevBtn.appendChild(svgIcon(['M10 3.5L5.5 8 10 12.5'], 13));
    prevBtn.addEventListener('click', function () { stepSelection(-1); });
    var nextBtn = el('button', 'btn btn-ghost btn-icon');
    nextBtn.type = 'button';
    nextBtn.title = 'Next (j)';
    nextBtn.appendChild(svgIcon(['M6 3.5L10.5 8 6 12.5'], 13));
    nextBtn.addEventListener('click', function () { stepSelection(1); });
    stepper.appendChild(prevBtn);
    stepper.appendChild(nextBtn);
    topRow.appendChild(stepper);

    hd.appendChild(topRow);
    hd.appendChild(el('h2', 'insp-title', displayTitle(item)));
    var inspSub = displaySubtitle(item);
    if (inspSub || item.badge) {
      hd.appendChild(el('div', 'insp-sub mono', [inspSub, item.badge].filter(Boolean).join(' / ')));
    }
    aside.appendChild(hd);

    var band = el('div', 'metric-band');
    var density = item.text_tokens > 0 ? (item.char_count / item.text_tokens).toFixed(2) + ' ch/tok' : '-';
    var mItems = [
      [t('tokens'), fmtInt(item.tokens) + '  (' + fmtPct(pct) + ')'],
      [t('cacheStat'), fmtInt(item.cached_tokens) + '  ' + cacheLabel(item.cache_status)],
      [t('coord'), '@' + fmtInt(item.token_offset) + '  #' + item.order_index],
      [t('density'), fmtInt(item.char_count) + '  ' + density]
    ];
    mItems.forEach(function (pair) {
      var cell = el('div', 'metric-item');
      cell.appendChild(el('span', 'metric-k', pair[0]));
      cell.appendChild(el('span', 'metric-v mono', pair[1]));
      band.appendChild(cell);
    });
    aside.appendChild(band);

    var metaLine = el('div', 'meta-line');
    function addMeta(k, v) {
      if (!v) return;
      var kv = el('span', 'meta-kv');
      kv.appendChild(el('span', null, k));
      kv.appendChild(el('span', 'mono', v));
      metaLine.appendChild(kv);
    }
    addMeta(t('hash'), item.content_hash);
    addMeta(t('role'), item.origin_role);
    addMeta(t('harness'), [item.harness, item.rule_id].filter(Boolean).join(' / '));
    if (item.media_tokens > 0) {
      addMeta(t('textMediaSplit'), fmtInt(item.text_tokens) + ' / ' + fmtInt(item.media_tokens));
    }
    aside.appendChild(metaLine);

    if (Array.isArray(item.tool_call_ids) && item.tool_call_ids.length) {
      var lb = el('div', 'link-band');
      lb.appendChild(el('span', 'metric-k', t('linkedCalls')));
      item.tool_call_ids.forEach(function (cid) {
        var b = el('button', 'btn mono', cid);
        b.type = 'button';
        b.addEventListener('click', function () { selectToolCallGroup(cid); });
        lb.appendChild(b);
      });
      aside.appendChild(lb);
    }

    var hasSpans = Array.isArray(item.spans) && item.spans.length > 1;
    var hasMedia = Array.isArray(item.media) && item.media.length > 0;
    if (state.inspTab === 'spans' && !hasSpans) state.inspTab = 'payload';
    if (state.inspTab === 'media' && !hasMedia) state.inspTab = 'payload';

    var tabBar = el('div', 'insp-tabs');
    var tabs = el('div', 'tab-list');
    var tabDefs = [['payload', t('tabPayload')]];
    if (hasSpans) tabDefs.push(['spans', t('tabSpans') + ' (' + item.spans.length + ')']);
    if (hasMedia) tabDefs.push(['media', t('tabMedia') + ' (' + item.media.length + ')']);
    tabDefs.forEach(function (td) {
      var tb = el('button', 'tab-btn' + (state.inspTab === td[0] ? ' active' : ''), td[1]);
      tb.type = 'button';
      tb.addEventListener('click', function () {
        state.inspTab = td[0];
        updateInspector();
      });
      tabs.appendChild(tb);
    });
    tabBar.appendChild(tabs);
    aside.appendChild(tabBar);

    function renderMediaGallery(tabOnly) {
      var gal = el('div', 'media-gallery' + (tabOnly ? ' tab-only' : ''));
      item.media.forEach(function (med) {
        var card = el('div', 'media-card-box');
        var chd = el('div', 'media-card-hd');
        var kind = el('span', 'media-card-kind');
        kind.appendChild(modalityIconSvg(med.type));
        kind.appendChild(el('span', null, t('mod_' + med.type) || med.type));
        if (med.detail) kind.appendChild(el('span', 'pill-pct mono', med.detail));
        chd.appendChild(kind);
        var specs = [med.mime_type, med.size_bytes ? fmtBytes(med.size_bytes) : null, med.slot !== null && med.slot !== undefined ? 'slot #' + med.slot : null].filter(Boolean).join(' / ');
        chd.appendChild(el('span', 'mono', specs));
        card.appendChild(chd);

        if (med.url && isSafeMediaUrl(med.url)) {
          if (med.type === 'image') {
            var img = document.createElement('img');
            img.className = 'media-preview-img';
            img.src = med.url;
            img.alt = med.mime_type || 'image';
            img.addEventListener('click', function () { img.classList.toggle('expanded'); });
            card.appendChild(img);
          } else if (med.type === 'audio' && med.url.indexOf('data:audio/') === 0) {
            var aud = document.createElement('audio');
            aud.className = 'media-audio';
            aud.controls = true;
            aud.preload = 'metadata';
            aud.src = med.url;
            card.appendChild(aud);
          } else if (med.url.indexOf('http://') === 0 || med.url.indexOf('https://') === 0) {
            var lnk = el('a', 'mono', med.url);
            lnk.href = med.url;
            lnk.target = '_blank';
            lnk.rel = 'noopener noreferrer';
            card.appendChild(lnk);
          }
        }
        if (med.slot !== null && med.slot !== undefined) {
          var cmd = 'spolia media --input request.json --slot ' + med.slot + ' --output slot-' + med.slot + '.' + mediaExt(med.mime_type, med.type);
          var sbar = el('div', 'media-slot-bar');
          sbar.appendChild(el('span', 'mono diag-row-sub', cmd));
          var cpSlot = el('button', 'btn btn-ghost', t('copySlotCmd'));
          cpSlot.type = 'button';
          (function (cmdTxt, bNode) {
            bNode.addEventListener('click', function () {
              if (navigator.clipboard && navigator.clipboard.writeText) {
                navigator.clipboard.writeText(cmdTxt).then(function () {
                  bNode.textContent = t('copied');
                  setTimeout(function () { bNode.textContent = t('copySlotCmd'); }, 1200);
                });
              }
            });
          })(cmd, cpSlot);
          sbar.appendChild(cpSlot);
          card.appendChild(sbar);
        }
        gal.appendChild(card);
      });
      return gal;
    }

    var body = el('div', 'insp-body');
    if (state.inspTab === 'spans' && hasSpans) {
      var slist = el('div', 'span-list');
      item.spans.slice(0, 60).forEach(function (sp) {
        var row = el('div', 'span-row');
        var top = el('div', 'span-top mono');
        top.appendChild(el('span', null, '#' + sp.order_index + '  @' + fmtInt(sp.token_offset)));
        top.appendChild(el('span', null, fmtInt(sp.tokens) + ' tok  ' + cacheLabel(sp.cache_status)));
        row.appendChild(top);
        var bg = el('div', 'span-bar-bg');
        var fg = el('div', 'span-bar-fg');
        var leftPct = prompt > 0 ? (sp.token_offset / prompt) * 100 : 0;
        var widthPct = prompt > 0 ? Math.max(1.2, (sp.tokens / prompt) * 100) : 2;
        fg.style.left = Math.min(98, leftPct).toFixed(2) + '%';
        fg.style.width = Math.min(100 - leftPct, widthPct).toFixed(2) + '%';
        fg.style.background = resolveHue(item, sp.cache_status);
        bg.appendChild(fg);
        row.appendChild(bg);
        row.appendChild(el('div', 'diag-row-sub mono', sp.content_hash + '  (' + fmtInt(sp.char_count) + ' ch)'));
        slist.appendChild(row);
      });
      body.appendChild(slist);
    } else if (state.inspTab === 'media' && hasMedia) {
      body.appendChild(renderMediaGallery(true));
    } else {
      if (hasMedia) body.appendChild(renderMediaGallery(false));
      if (!item.content) {
        body.appendChild(el('div', 'empty-box', item.char_count > 0 ? t('summaryOnlyNote') : t('emptyContent')));
      } else {
        var ctb = el('div', 'code-toolbar');
        var leftMeta = el('span', 'metric-k mono', fmtInt(item.char_count) + ' ch' + (item.content_truncated ? ' (' + t('truncatedNote') + ')' : ''));
        ctb.appendChild(leftMeta);
        var btnGrp = el('div', 'insp-stepper');

        var canPretty = item.content.trim()[0] === '{' || item.content.trim()[0] === '[';
        if (canPretty) {
          var pjBtn = el('button', 'btn btn-ghost' + (state.prettyJson ? ' active' : ''), state.prettyJson ? t('rawText') : t('prettyJson'));
          pjBtn.type = 'button';
          pjBtn.addEventListener('click', function () {
            state.prettyJson = !state.prettyJson;
            updateInspector();
          });
          btnGrp.appendChild(pjBtn);
        }

        var wrapBtn = el('button', 'btn btn-ghost' + (state.wrapCode ? ' active' : ''), t('wrap'));
        wrapBtn.type = 'button';
        wrapBtn.addEventListener('click', function () {
          state.wrapCode = !state.wrapCode;
          updateInspector();
        });
        btnGrp.appendChild(wrapBtn);

        var copyBtn = el('button', 'btn', t('copy'));
        copyBtn.type = 'button';
        copyBtn.addEventListener('click', function () {
          if (navigator.clipboard && navigator.clipboard.writeText) {
            navigator.clipboard.writeText(item.content).then(function () {
              copyBtn.textContent = t('copied');
              setTimeout(function () { copyBtn.textContent = t('copy'); }, 1200);
            });
          }
        });
        btnGrp.appendChild(copyBtn);
        ctb.appendChild(btnGrp);
        body.appendChild(ctb);

        var expanded = state.expandedContentIds.has(item.id) || item.content.length <= INITIAL_PREVIEW_CHARS;
        var rawSlice = expanded ? item.content : item.content.slice(0, INITIAL_PREVIEW_CHARS) + '\n...';
        body.appendChild(renderCodeViewer(formatDisplayContent(rawSlice)));

        if (!expanded) {
          var expBtn = el('button', 'btn', t('expandAll') + ' (' + fmtInt(item.content.length) + ')');
          expBtn.type = 'button';
          expBtn.addEventListener('click', function () {
            state.expandedContentIds.add(item.id);
            updateInspector();
          });
          body.appendChild(expBtn);
        }
      }
    }
    aside.appendChild(body);
  }

  function renderLowerContent(report) {
    var body = refs.lowerBody;
    if (!body) return;
    body.textContent = '';
    domIndex.rowsById.clear();

    if (state.lowerTab === 'insights' && report.insights) {
      renderDiagnosticsGrid(body, report.insights);
    } else {
      renderLedgerTable(body, report);
    }
    syncInteractiveClasses();
  }

  function renderDiagnosticsGrid(container, ins) {
    var cols = el('div', 'diag-columns');

    var c1 = el('div', 'diag-col');
    c1.appendChild(el('div', 'diag-col-hd', t('insightsCache')));
    c1.appendChild(el('div', 'diag-stat-line mono', t('staticPrefix') + ' ' + fmtInt(ins.cache.static_prefix_tokens) + '   ' + t('headroom') + ' ' + fmtInt(ins.cache.cacheable_headroom_tokens)));
    var l1 = el('div', 'diag-list');
    if (ins.cache.prefix_break_item_id) {
      var br = el('div', 'diag-row clickable');
      var bm = el('div', 'diag-row-main');
      bm.appendChild(el('span', null, t('prefixBreak')));
      bm.appendChild(el('span', 'mono', '@' + fmtInt(ins.cache.prefix_break_token_offset)));
      br.appendChild(bm);
      br.appendChild(el('div', 'diag-row-sub mono', ins.cache.prefix_break_item_id));
      br.addEventListener('click', function () { selectItem(ins.cache.prefix_break_item_id, [ins.cache.prefix_break_item_id], true); });
      l1.appendChild(br);
    }
    (ins.cache.volatile_prefix_signals || []).slice(0, 6).forEach(function (sig) {
      var r = el('div', 'diag-row clickable');
      var m = el('div', 'diag-row-main');
      m.appendChild(el('span', 'mono', sig.kind));
      m.appendChild(el('span', 'mono', sig.item_id));
      r.appendChild(m);
      r.appendChild(el('div', 'diag-row-sub mono', sig.sample));
      r.addEventListener('click', function () { selectItem(sig.item_id, [sig.item_id], true); });
      l1.appendChild(r);
    });
    if (!l1.childNodes.length) l1.appendChild(el('div', 'diag-row-sub', t('noFindings')));
    c1.appendChild(l1);
    cols.appendChild(c1);

    var c2 = el('div', 'diag-col');
    c2.appendChild(el('div', 'diag-col-hd', t('insightsTools')));
    c2.appendChild(el('div', 'diag-stat-line mono', t('declaredTools') + ' ' + fmtInt(ins.tools.declared_count) + ' (' + fmtInt(ins.tools.declared_tokens) + ' tok)   ' + t('unusedRatio') + ' ' + fmtPct(ins.tools.unused_tool_ratio)));
    var l2 = el('div', 'diag-list');
    (ins.tools.mcp_servers || []).slice(0, 4).forEach(function (srv) {
      var r = el('div', 'diag-row');
      var m = el('div', 'diag-row-main');
      m.appendChild(el('span', 'mono', 'mcp:' + srv.server));
      m.appendChild(el('span', 'mono', fmtInt(srv.tokens) + ' tok'));
      r.appendChild(m);
      r.appendChild(el('div', 'diag-row-sub mono', srv.tool_count + ' tools / ' + srv.call_count + ' calls'));
      l2.appendChild(r);
    });
    (ins.tools.error_streaks || []).slice(0, 4).forEach(function (st) {
      var r = el('div', 'diag-row clickable');
      var m = el('div', 'diag-row-main');
      m.appendChild(el('span', 'mono', st.tool_name + ' x' + st.streak_len));
      m.appendChild(el('span', 'mono', fmtInt(st.tokens) + ' tok'));
      r.appendChild(m);
      r.appendChild(el('div', 'diag-row-sub mono', (st.item_ids || []).join(', ')));
      r.addEventListener('click', function () {
        if (st.item_ids && st.item_ids.length) selectItem(st.item_ids[0], st.item_ids, true);
      });
      l2.appendChild(r);
    });
    if (!l2.childNodes.length) l2.appendChild(el('div', 'diag-row-sub', t('noFindings')));
    c2.appendChild(l2);
    cols.appendChild(c2);

    var c3 = el('div', 'diag-col');
    c3.appendChild(el('div', 'diag-col-hd', t('insightsRedundancy')));
    c3.appendChild(el('div', 'diag-stat-line mono', t('wastedTokens') + ' ' + fmtInt(ins.redundancy.total_wasted_tokens) + ' tok'));
    var l3 = el('div', 'diag-list');
    (ins.redundancy.duplicate_groups || []).slice(0, 4).forEach(function (dg) {
      var r = el('div', 'diag-row clickable');
      var m = el('div', 'diag-row-main');
      m.appendChild(el('span', 'mono', dg.label));
      m.appendChild(el('span', 'mono', 'x' + dg.count + ' (-' + fmtInt(dg.wasted_tokens) + ')'));
      r.appendChild(m);
      r.appendChild(el('div', 'diag-row-sub mono', dg.kind));
      r.addEventListener('click', function () {
        if (dg.item_ids && dg.item_ids.length) selectItem(dg.item_ids[0], dg.item_ids, true);
      });
      l3.appendChild(r);
    });
    (ins.redundancy.low_efficiency_items || []).slice(0, 3).forEach(function (le) {
      var r = el('div', 'diag-row clickable');
      var m = el('div', 'diag-row-main');
      m.appendChild(el('span', 'mono', translateBuiltinText(le.title, null)));
      m.appendChild(el('span', 'mono', le.chars_per_token + ' ch/tok'));
      r.appendChild(m);
      r.addEventListener('click', function () { selectItem(le.item_id, [le.item_id], true); });
      l3.appendChild(r);
    });
    if (!l3.childNodes.length) l3.appendChild(el('div', 'diag-row-sub', t('noFindings')));
    c3.appendChild(l3);
    cols.appendChild(c3);

    var c4 = el('div', 'diag-col');
    c4.appendChild(el('div', 'diag-col-hd', t('insightsConv')));
    c4.appendChild(el('div', 'diag-stat-line mono', t('turnsLabel') + ' ' + fmtInt(ins.conversation.turn_count) + '   ' + t('compactions') + ' ' + fmtInt(ins.conversation.compaction_count)));
    var turns = ins.conversation.turns || [];
    if (turns.length) {
      var maxCum = turns.reduce(function (a, x) { return Math.max(a, x.cumulative_tokens || 0); }, 1);
      var chart = el('div', 'turn-chart');
      turns.slice(-24).forEach(function (turn) {
        var bar = el('div', 'turn-col' + (turn.error_count > 0 ? ' err' : ''));
        bar.style.height = Math.max(10, Math.round((turn.cumulative_tokens / maxCum) * 100)) + '%';
        bar.title = t('laneTurn') + ' #' + turn.turn_index + ': +' + fmtInt(turn.tokens) + ' tok (total ' + fmtInt(turn.cumulative_tokens) + ')';
        chart.appendChild(bar);
      });
      c4.appendChild(chart);
    }
    cols.appendChild(c4);

    container.appendChild(cols);
  }

  function renderLedgerTable(container, report) {
    var wrap = el('div', 'ledger-wrap');
    var table = el('table', 'ledger');
    var thead = el('thead');
    var htr = el('tr');
    var cols = [
      [null, t('colTitle'), false],
      [null, t('colRegion'), false],
      ['order', t('colOrder'), true],
      ['offset', t('colOffset'), true],
      ['tokens', t('colTokens'), true],
      ['cached', t('colCache'), true],
      ['density', t('colDensity'), true]
    ];
    cols.forEach(function (c) {
      var th = el('th', c[2] ? 'num-col' : '');
      if (c[0]) {
        var btn = el('button', null, c[1] + (state.sortKey === c[0] ? (state.sortDir === 'asc' ? ' ▲' : ' ▼') : ''));
        btn.type = 'button';
        btn.addEventListener('click', function () {
          if (state.sortKey === c[0]) state.sortDir = state.sortDir === 'asc' ? 'desc' : 'asc';
          else { state.sortKey = c[0]; state.sortDir = (c[0] === 'order' || c[0] === 'offset') ? 'asc' : 'desc'; }
          renderLowerContent(report);
        });
        th.appendChild(btn);
      } else {
        th.textContent = c[1];
      }
      htr.appendChild(th);
    });
    thead.appendChild(htr);
    table.appendChild(thead);

    var tbody = el('tbody');
    var q = state.search.trim().toLowerCase();
    var prompt = (report.summary && report.summary.prompt_tokens) || 1;
    var list = (report.items || []).filter(function (it) {
      if (state.zoomCategory && it.category !== state.zoomCategory) return false;
      return matchesSearch(it, q);
    });
    list.sort(function (a, b) {
      var mult = state.sortDir === 'asc' ? 1 : -1;
      var av = a.tokens;
      var bv = b.tokens;
      if (state.sortKey === 'order') { av = a.order_index; bv = b.order_index; }
      else if (state.sortKey === 'offset') { av = a.token_offset; bv = b.token_offset; }
      else if (state.sortKey === 'cached') { av = a.cached_tokens; bv = b.cached_tokens; }
      else if (state.sortKey === 'density') {
        av = a.text_tokens > 0 ? a.char_count / a.text_tokens : 0;
        bv = b.text_tokens > 0 ? b.char_count / b.text_tokens : 0;
      }
      return (av - bv) * mult;
    });

    list.slice(0, 300).forEach(function (item) {
      var tr = el('tr');
      var tdT = el('td');
      tdT.appendChild(el('strong', null, displayTitle(item)));
      var rowSub = displaySubtitle(item);
      if (rowSub) tdT.appendChild(el('div', 'diag-row-sub mono', rowSub));
      tr.appendChild(tdT);

      var tdC = el('td');
      var sw = el('span', 'swatch');
      sw.style.background = CAT_HUE[item.category] || 'var(--hue-message)';
      sw.style.display = 'inline-block';
      sw.style.marginRight = '6px';
      tdC.appendChild(sw);
      tdC.appendChild(document.createTextNode(categoryLabel(item.category, item.category)));
      tr.appendChild(tdC);

      tr.appendChild(el('td', 'num-col mono', '#' + item.order_index));
      tr.appendChild(el('td', 'num-col mono', '@' + fmtInt(item.token_offset)));

      var tdTok = el('td', 'num-col mono');
      var tbWrap = el('div', 'tok-bar-cell');
      var mbg = el('div', 'tok-micro-bg');
      var mfg = el('div', 'tok-micro-fg');
      mfg.style.width = Math.max(2, Math.min(100, (item.tokens / prompt) * 100)).toFixed(1) + '%';
      mfg.style.background = CAT_HUE[item.category] || 'var(--hue-message)';
      mbg.appendChild(mfg);
      tbWrap.appendChild(mbg);
      tbWrap.appendChild(el('span', null, fmtInt(item.tokens)));
      tdTok.appendChild(tbWrap);
      tr.appendChild(tdTok);

      tr.appendChild(el('td', 'num-col mono', cacheLabel(item.cache_status)));
      tr.appendChild(el('td', 'num-col mono', item.text_tokens > 0 ? (item.char_count / item.text_tokens).toFixed(2) : '-'));

      tr.addEventListener('mouseenter', function () { setHoveredId(item.id); });
      tr.addEventListener('mouseleave', function () { setHoveredId(null); });
      tr.addEventListener('click', function () { selectItem(item.id, null, false); });
      domIndex.rowsById.set(item.id, tr);
      tbody.appendChild(tr);
    });

    table.appendChild(tbody);
    wrap.appendChild(table);
    container.appendChild(wrap);
  }

  function updateVisualViews() {
    if (!state.report) return;
    renderHeatmapCanvas(state.report);
    renderLowerContent(state.report);
  }

  function bindSplitResizer(handle) {
    handle.addEventListener('mousedown', function (evt) {
      evt.preventDefault();
      handle.classList.add('dragging');
      function onMove(e) {
        var nextW = Math.max(340, Math.min(680, window.innerWidth - e.clientX));
        document.documentElement.style.setProperty('--inspector-w', nextW + 'px');
      }
      function onUp() {
        handle.classList.remove('dragging');
        window.removeEventListener('mousemove', onMove);
        window.removeEventListener('mouseup', onUp);
      }
      window.addEventListener('mousemove', onMove);
      window.addEventListener('mouseup', onUp);
    });
  }

  function mountWorkbench() {
    var report = state.report;
    if (!report) return;
    if (resizeObs) {
      resizeObs.disconnect();
      resizeObs = null;
    }
    appEl.textContent = '';
    dropEl.textContent = t('dropPrompt');

    appEl.appendChild(renderHeader(report));
    appEl.appendChild(renderControls(report));
    appEl.appendChild(renderFilterStrip(report));

    var mode = report.meta && report.meta.counting_mode;
    if (!report.supported || (mode && mode !== 'calibrated' && mode !== 'estimated')) {
      var ds = el('div', 'degraded-strip');
      ds.appendChild(el('strong', null, t('degradedTitle')));
      ds.appendChild(el('span', 'mono', String(mode || 'unsupported')));
      if (report.unsupported_reason) ds.appendChild(el('span', null, displayUnsupportedReason(report.unsupported_reason)));
      appEl.appendChild(ds);
    }

    var split = el('div', 'wb-split');
    var stageCol = el('div', 'stage-col');

    var ribBar = el('div', 'ribbon-bar');
    var ribMeta = el('div', 'ribbon-meta');
    ribMeta.appendChild(el('span', null, t('ribbonLabel')));
    ribMeta.appendChild(el('span', 'mono', '0  ->  ' + fmtInt((report.summary && report.summary.prompt_tokens) || 0) + ' tok'));
    ribBar.appendChild(ribMeta);
    var ribTrack = el('div', 'ribbon-track');
    refs.ribbonTrack = ribTrack;
    ribBar.appendChild(ribTrack);
    stageCol.appendChild(ribBar);

    var zoomBar = el('div', 'zoom-bar');
    zoomBar.style.display = state.zoomCategory ? 'flex' : 'none';
    var zLeft = el('div', 'hd-left');
    var zBtn = el('button', 'btn', t('zoomBack'));
    zBtn.type = 'button';
    zBtn.addEventListener('click', function () {
      state.zoomCategory = null;
      mountWorkbench();
    });
    zLeft.appendChild(zBtn);
    zLeft.appendChild(el('span', 'mono', state.zoomCategory ? categoryLabel(state.zoomCategory, state.zoomCategory) : ''));
    zoomBar.appendChild(zLeft);
    zoomBar.appendChild(el('span', 'metric-k', t('escHint')));
    refs.zoomBar = zoomBar;
    stageCol.appendChild(zoomBar);

    var stage = el('div', 'hm-stage');
    stage.id = 'spolia-hm-stage';
    refs.stage = stage;
    stageCol.appendChild(stage);

    var handle = el('div', 'split-handle');
    handle.title = 'Resize inspector';
    bindSplitResizer(handle);

    var inspector = el('aside', 'inspector-col');
    inspector.id = 'spolia-inspector';
    refs.inspector = inspector;

    split.appendChild(stageCol);
    split.appendChild(handle);
    split.appendChild(inspector);
    appEl.appendChild(split);

    var lower = el('section', 'wb-lower');
    var lTabs = el('div', 'lower-tabs');
    var ltList = el('div', 'tab-list');
    var hasInsights = !!report.insights;
    if (!hasInsights && state.lowerTab === 'insights') state.lowerTab = 'ledger';
    var lDefs = [];
    if (hasInsights) lDefs.push(['insights', t('tabInsights')]);
    lDefs.push(['ledger', t('tabLedger') + ' (' + fmtInt((report.items || []).length) + ')']);
    lDefs.forEach(function (ld) {
      var tb = el('button', 'tab-btn' + (state.lowerTab === ld[0] ? ' active' : ''), ld[1]);
      tb.type = 'button';
      tb.addEventListener('click', function () {
        state.lowerTab = ld[0];
        var siblings = ltList.querySelectorAll('.tab-btn');
        for (var k = 0; k < siblings.length; k++) siblings[k].classList.remove('active');
        tb.classList.add('active');
        renderLowerContent(report);
      });
      ltList.appendChild(tb);
    });
    lTabs.appendChild(ltList);
    lTabs.appendChild(el('span', 'metric-k mono kbd-hint', 'j/k step  / search  1/2 view  c color  Esc reset'));
    lower.appendChild(lTabs);

    var lBody = el('div', 'lower-body');
    refs.lowerBody = lBody;
    lower.appendChild(lBody);
    appEl.appendChild(lower);

    renderRibbonTrack(report);
    renderHeatmapCanvas(report);
    updateInspector();
    renderLowerContent(report);

    if (typeof ResizeObserver !== 'undefined') {
      resizeObs = new ResizeObserver(function () {
        if (state.layout === 'treemap') renderHeatmapCanvas(report);
      });
      resizeObs.observe(stage);
    }
  }

  function loadReportObject(obj) {
    if (!obj || typeof obj !== 'object' || !obj.meta || !obj.summary) {
      window.alert(t('invalidJson'));
      return;
    }
    state.report = obj;
    state.lang = detectLang(obj);
    state.zoomCategory = null;
    state.hoverCategory = null;
    state.search = '';
    state.selectedId = obj.items && obj.items.length ? obj.items[0].id : null;
    state.hoveredId = null;
    state.highlightIds = new Set();
    state.expandedContentIds = new Set();
    state.diagIndex = buildDiagIndex(obj);
    var maxT = 1;
    (obj.items || []).forEach(function (it) { if (it.tokens > maxT) maxT = it.tokens; });
    state.maxItemTokens = maxT;
    document.documentElement.lang = state.lang;
    document.documentElement.setAttribute('data-theme', state.theme);
    mountWorkbench();
  }

  function handleJsonFile(file) {
    if (!file) return;
    var reader = new FileReader();
    reader.onload = function () {
      try {
        loadReportObject(JSON.parse(String(reader.result || '')));
      } catch (_err) {
        window.alert(t('invalidJson'));
      }
    };
    reader.readAsText(file);
  }

  fileInputEl.addEventListener('change', function (evt) {
    var f = evt.target.files && evt.target.files[0];
    if (f) handleJsonFile(f);
    evt.target.value = '';
  });

  window.addEventListener('dragover', function (evt) {
    evt.preventDefault();
    dropEl.classList.add('active');
  });
  window.addEventListener('dragleave', function (evt) {
    if (!evt.relatedTarget) dropEl.classList.remove('active');
  });
  window.addEventListener('drop', function (evt) {
    evt.preventDefault();
    dropEl.classList.remove('active');
    var f = evt.dataTransfer && evt.dataTransfer.files && evt.dataTransfer.files[0];
    if (f) handleJsonFile(f);
  });

  window.addEventListener('keydown', function (evt) {
    var tag = document.activeElement && document.activeElement.tagName;
    var inInput = tag === 'INPUT' || tag === 'TEXTAREA';
    if (evt.key === 'Escape') {
      if (inInput) document.activeElement.blur();
      if (state.highlightIds.size || state.zoomCategory || state.search) {
        state.highlightIds = new Set();
        state.zoomCategory = null;
        state.search = '';
        mountWorkbench();
      }
      return;
    }
    if (inInput || evt.metaKey || evt.ctrlKey || evt.altKey) return;
    if (evt.key === '/') {
      evt.preventDefault();
      if (refs.searchInput) refs.searchInput.focus();
    } else if (evt.key === 'j' || evt.key === 'ArrowRight') {
      stepSelection(1);
    } else if (evt.key === 'k' || evt.key === 'ArrowLeft') {
      stepSelection(-1);
    } else if (evt.key === '1' && state.layout !== 'treemap') {
      state.layout = 'treemap';
      mountWorkbench();
    } else if (evt.key === '2' && state.layout !== 'wafer') {
      state.layout = 'wafer';
      mountWorkbench();
    } else if (evt.key === 'c') {
      var order = ['category', 'cache', 'diagnostics'];
      state.colorMode = order[(order.indexOf(state.colorMode) + 1) % order.length];
      mountWorkbench();
    }
  });

  var dataNode = document.getElementById('spolia-report-data');
  if (dataNode) {
    try {
      loadReportObject(JSON.parse(dataNode.textContent || '{}'));
    } catch (_err) {
      appEl.appendChild(el('div', 'empty-box', 'Failed to parse embedded spolia JSON payload.'));
    }
  }
})();
