from __future__ import annotations


def build_splash_html() -> str:
    """Quiet Luxury skeleton splash mirroring Reach Studio's exact split-screen geometry."""
    return """<!DOCTYPE html>
<html lang="ru" data-theme="dark">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Reach Studio</title>
<style>
  :root {
    color-scheme: dark;
    --bg: #08080a;
    --surface: #131317;
    --surface-2: #18181f;
    --ink: #f4f4f5;
    --muted: #8e8e93;
    --line: rgba(255, 255, 255, 0.06);
    --bevel-top: rgba(255, 255, 255, 0.075);
    --neg: #ff6961;
    --radius-lg: 16px;
    --radius-md: 10px;
    --spring: cubic-bezier(0.22, 1, 0.36, 1);
  }

  * { box-sizing: border-box; }
  html, body {
    margin: 0;
    padding: 0;
    width: 100%;
    height: 100%;
    overflow: hidden;
    background: var(--bg);
    color: var(--ink);
    font-family: -apple-system, BlinkMacSystemFont, 'SF Pro Display', 'SF Pro Text', 'Segoe UI Variable', 'Segoe UI', system-ui, sans-serif;
    -webkit-font-smoothing: antialiased;
    user-select: none;
  }

  .shell {
    height: 100%;
    display: flex;
    flex-direction: column;
    opacity: 1;
    transition: opacity 150ms ease;
  }
  .shell.leaving {
    opacity: 0;
  }

  .topbar {
    height: 52px;
    padding: 0 32px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    background: var(--bg);
    border-bottom: 1px solid var(--line);
    flex-shrink: 0;
  }
  .brand-name {
    font-size: 1.02rem;
    font-weight: 600;
    letter-spacing: -0.025em;
    line-height: 1;
    color: var(--ink);
  }
  .nav-skel {
    display: flex;
    align-items: center;
    gap: 10px;
  }
  .pill-skel {
    height: 26px;
    border-radius: 999px;
    background: rgba(255, 255, 255, 0.045);
  }
  .pill-skel.w1 { width: 72px; }
  .pill-skel.w2 { width: 122px; }
  .pill-skel.dot { width: 28px; height: 28px; border-radius: 50%; margin-left: 2px; }

  .studio {
    flex: 1 1 auto;
    display: grid;
    grid-template-columns: minmax(380px, 55%) minmax(340px, 45%);
    height: calc(100vh - 52px);
    overflow: hidden;
  }

  .pane-left {
    display: flex;
    flex-direction: column;
    height: 100%;
    padding: 18px 18px 18px 22px;
    gap: 12px;
  }

  .shimmer {
    position: relative;
    overflow: hidden;
    background: var(--surface);
  }
  .shimmer::after {
    content: "";
    position: absolute;
    inset: 0;
    transform: translateX(-100%);
    background: linear-gradient(
      90deg,
      rgba(255, 255, 255, 0) 0%,
      rgba(255, 255, 255, 0.028) 50%,
      rgba(255, 255, 255, 0) 100%
    );
    animation: sweep 2.2s ease-in-out infinite;
  }
  @keyframes sweep {
    0% { transform: translateX(-100%); }
    100% { transform: translateX(100%); }
  }

  .editor-skel {
    flex: 1 1 auto;
    border-radius: var(--radius-lg);
    box-shadow: inset 0 1px 0 var(--bevel-top), inset 0 0 0 1px rgba(255, 255, 255, 0.035);
    display: flex;
    flex-direction: column;
    min-height: 220px;
  }
  .editor-head {
    height: 44px;
    padding: 0 20px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    border-bottom: 1px solid var(--line);
  }
  .head-pills {
    display: flex;
    gap: 8px;
  }
  .chip-skel {
    height: 16px;
    border-radius: 5px;
    background: rgba(255, 255, 255, 0.04);
  }
  .editor-lines {
    padding: 24px 22px;
    display: flex;
    flex-direction: column;
    gap: 14px;
  }
  .line-skel {
    height: 10px;
    border-radius: 4px;
    background: rgba(255, 255, 255, 0.038);
  }
  .line-skel.gap { margin-top: 12px; }

  .toolbar-skel {
    height: 40px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
  }
  .toolbar-left {
    display: flex;
    align-items: center;
    gap: 10px;
  }
  .seg-skel {
    width: 214px;
    height: 36px;
    border-radius: var(--radius-md);
    box-shadow: inset 0 0 0 1px rgba(255, 255, 255, 0.04);
  }
  .dt-skel {
    width: 150px;
    height: 36px;
    border-radius: var(--radius-md);
    box-shadow: inset 0 0 0 1px rgba(255, 255, 255, 0.03);
  }
  .btn-skel {
    width: 128px;
    height: 36px;
    border-radius: var(--radius-md);
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.06), inset 0 0 0 1px rgba(255, 255, 255, 0.045);
  }

  .pane-right {
    display: flex;
    align-items: center;
    justify-content: center;
    padding: 24px;
  }
  .status-row {
    display: inline-flex;
    align-items: center;
    gap: 10px;
    color: var(--muted);
    font-size: 0.84rem;
    font-weight: 500;
    letter-spacing: -0.01em;
    max-width: 340px;
    text-align: center;
  }
  .pulse-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: var(--ink);
    opacity: 0.7;
    flex-shrink: 0;
    animation: breathe 1.8s ease-in-out infinite;
  }
  @keyframes breathe {
    0%, 100% { opacity: 0.28; transform: scale(0.88); }
    50% { opacity: 0.9; transform: scale(1); }
  }
  .status-row.error {
    color: var(--neg);
  }
  .status-row.error .pulse-dot {
    background: var(--neg);
    opacity: 1;
    animation: none;
  }
  .status-text {
    transition: opacity 160ms var(--spring);
  }
  .status-text.swapping {
    opacity: 0;
  }
</style>
</head>
<body>
  <div class="shell" id="shell">
    <header class="topbar">
      <div class="brand-name">Reach Studio</div>
      <div class="nav-skel" aria-hidden="true">
        <div class="pill-skel w1"></div>
        <div class="pill-skel w2"></div>
        <div class="pill-skel dot"></div>
      </div>
    </header>

    <main class="studio">
      <div class="pane-left" aria-hidden="true">
        <div class="editor-skel shimmer">
          <div class="editor-head">
            <div class="head-pills">
              <div class="chip-skel" style="width: 48px;"></div>
              <div class="chip-skel" style="width: 70px;"></div>
              <div class="chip-skel" style="width: 48px;"></div>
            </div>
            <div class="chip-skel" style="width: 56px;"></div>
          </div>
          <div class="editor-lines">
            <div class="line-skel" style="width: 18%;"></div>
            <div class="line-skel" style="width: 62%;"></div>
            <div class="line-skel" style="width: 48%;"></div>
            <div class="line-skel gap" style="width: 14%;"></div>
            <div class="line-skel" style="width: 74%;"></div>
            <div class="line-skel" style="width: 58%;"></div>
            <div class="line-skel" style="width: 40%;"></div>
          </div>
        </div>
        <div class="toolbar-skel">
          <div class="toolbar-left">
            <div class="seg-skel shimmer"></div>
            <div class="dt-skel shimmer"></div>
          </div>
          <div class="btn-skel shimmer"></div>
        </div>
      </div>

      <div class="pane-right">
        <div class="status-row" id="statusRow" role="status" aria-live="polite">
          <span class="pulse-dot" aria-hidden="true"></span>
          <span class="status-text" id="statusText">Запуск сервера</span>
        </div>
      </div>
    </main>
  </div>

<script>
  (function () {
    const row = document.getElementById('statusRow');
    const textEl = document.getElementById('statusText');
    const shell = document.getElementById('shell');

    window.__setStatus = function (msg) {
      if (!textEl || !row) return;
      row.classList.remove('error');
      textEl.classList.add('swapping');
      window.setTimeout(function () {
        textEl.textContent = msg;
        textEl.classList.remove('swapping');
      }, 90);
    };

    window.__setError = function (msg) {
      if (!textEl || !row) return;
      row.classList.add('error');
      textEl.classList.remove('swapping');
      textEl.textContent = msg;
    };

    window.__finish = function () {
      if (shell) shell.classList.add('leaving');
    };
  })();
</script>
</body>
</html>
"""
