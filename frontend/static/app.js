const CurioApp = (() => {
  const TOKEN_KEY = "curio_jwt";

  function getToken() {
    return localStorage.getItem(TOKEN_KEY) || "";
  }

  function setToken(token) {
    if (token) {
      localStorage.setItem(TOKEN_KEY, token);
    }
  }

  function clearToken() {
    localStorage.removeItem(TOKEN_KEY);
  }

  function getSafeNextUrl() {
    const params = new URLSearchParams(window.location.search);
    const next = params.get("next");
    if (!next || !next.startsWith("/") || next.startsWith("//") || next.includes("\\")) {
      return "";
    }
    try {
      const parsed = new URL(next, window.location.origin);
      if (parsed.origin !== window.location.origin || !parsed.pathname.startsWith("/") || parsed.pathname.startsWith("//")) {
        return "";
      }
      return parsed.pathname + parsed.search + parsed.hash;
    } catch {
      return "";
    }
  }

  async function apiFetch(url, options = {}) {
    const headers = new Headers(options.headers || {});
    const token = getToken();
    if (token && !headers.has("Authorization")) {
      headers.set("Authorization", `Bearer ${token}`);
    }
    if (options.body && !headers.has("Content-Type")) {
      headers.set("Content-Type", "application/json");
    }

    const res = await fetch(url, {
      ...options,
      headers,
      credentials: "same-origin",
    });

    let data = null;
    try {
      data = await res.json();
    } catch {
      data = null;
    }

    if (!res.ok) {
      const detail = (data && (data.detail || data.message)) || `Request failed (${res.status})`;
      const err = new Error(detail);
      err.status = res.status;
      throw err;
    }
    return data;
  }

  async function requireAuth() {
    try {
      const data = await apiFetch("/api/preferences");
      return data;
    } catch (err) {
      if (err.status === 401) {
        clearToken();
        const current = window.location.pathname + window.location.search;
        window.location.replace(`/?next=${encodeURIComponent(current)}`);
      }
      throw err;
    }
  }

  function clearChatSessions() {
    Object.keys(sessionStorage).forEach((key) => {
      if (key.startsWith("curio_chat_")) {
        sessionStorage.removeItem(key);
      }
    });
  }

  async function logout() {
    clearToken();
    clearChatSessions();
    try {
      await fetch("/api/logout", { method: "POST", credentials: "same-origin" });
    } catch {
      // Ignore network hiccup on logout
    }
    window.location.replace("/");
  }

  function bindLogoutButtons() {
    document.querySelectorAll("[data-logout]").forEach((btn) => {
      btn.addEventListener("click", logout);
    });
  }

  return {
    getToken,
    setToken,
    clearToken,
    clearChatSessions,
    getSafeNextUrl,
    apiFetch,
    requireAuth,
    logout,
    bindLogoutButtons,
  };
})();

