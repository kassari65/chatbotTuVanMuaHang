(() => {
  const SESSION_KEY = "shopmind_session_id";
  const WISHLIST_KEY = "shopmind_wishlist";
  const urlApiOverride = new URLSearchParams(window.location.search).get("api");
  const API_BASE = String(urlApiOverride || window.SHOPMIND_API_BASE || "").replace(/\/+$/, "");

  function apiFetch(path, options) {
    const url = path.startsWith("http") ? path : `${API_BASE}${path}`;
    return fetch(url, options);
  }

  let sessionId = localStorage.getItem(SESSION_KEY);
  if (!sessionId) {
    sessionId = "sess_" + Math.random().toString(36).slice(2, 10) + "_" + Date.now().toString(36);
    localStorage.setItem(SESSION_KEY, sessionId);
  }
  let wishlist = new Set(JSON.parse(localStorage.getItem(WISHLIST_KEY) || "[]"));

  const CATEGORY_ICONS = {
    "Điện thoại & Máy tính bảng": "📱",
    "Laptop & Thiết bị tin học": "💻",
    "Tai nghe & Thiết bị âm thanh": "🎧",
    "Thời trang": "👕",
    "Giày dép & Balo": "🎒",
    "Điện gia dụng & Nhà cửa": "🏠",
    "Làm đẹp & Chăm sóc cá nhân": "✨",
    "Sách": "📚",
  };

  // State for storefront filtering, view mode ('home' | 'search'), & pagination
  const state = {
    view: "home",
    q: "",
    category: "",
    color: "",
    min_price: "",
    max_price: "",
    sort_by: "relevance",
    offset: 0,
    limit: 16,
    total_matched: 0,
    heroSlides: [],
    activeHeroIdx: 0,
    copilotOpen: false,
    copilotDocked: false,
  };

  // DOM refs
  const pageRoot = document.getElementById("pageRoot");
  const homeSections = document.getElementById("homeSections");
  const searchResultsHeader = document.getElementById("searchResultsHeader");
  const searchBreadcrumb = document.getElementById("searchBreadcrumb");
  const searchPageTitle = document.getElementById("searchPageTitle");
  const searchPageMeta = document.getElementById("searchPageMeta");
  const searchMatchNotice = document.getElementById("searchMatchNotice");
  const globalSearchForm = document.getElementById("globalSearchForm");
  const globalSearchInput = document.getElementById("globalSearchInput");
  const headerCategorySelect = document.getElementById("headerCategorySelect");
  const sidebarCategoryList = document.getElementById("sidebarCategoryList");
  const catalogHeading = document.getElementById("catalogHeading");
  const catalogSubhead = document.getElementById("catalogSubhead");
  const catalogGrid = document.getElementById("catalogGrid");
  const forYouGrid = document.getElementById("forYouGrid");
  const forYouBadge = document.getElementById("forYouBadge");
  const cartCrossSellBox = document.getElementById("cartCrossSellBox");
  const cartCrossSellList = document.getElementById("cartCrossSellList");
  const activeFiltersRow = document.getElementById("activeFiltersRow");
  const sortSelect = document.getElementById("sortSelect");
  const loadMoreBtn = document.getElementById("loadMoreBtn");
  const copilotPanel = document.getElementById("copilotPanel");
  const floatingAiBtn = document.getElementById("floatingAiBtn");
  const chatMessages = document.getElementById("chatMessages");
  const chatForm = document.getElementById("chatForm");
  const chatInput = document.getElementById("chatInput");
  const sendBtn = document.getElementById("sendBtn");
  const cartBadge = document.getElementById("cartBadge");
  const wishlistBadge = document.getElementById("wishlistBadge");
  const cartDrawer = document.getElementById("cartDrawer");
  const cartOverlay = document.getElementById("cartOverlay");
  const cartItemsContainer = document.getElementById("cartItemsContainer");
  const cartTotalAmount = document.getElementById("cartTotalAmount");
  const modalOverlay = document.getElementById("modalOverlay");
  const modalTitle = document.getElementById("modalTitle");
  const modalBody = document.getElementById("modalBody");
  const statsPopover = document.getElementById("statsPopover");
  const toastEl = document.getElementById("toast");

  let toastTimer = null;
  let heroTimer = null;

  function formatVnd(n) {
    if (n === null || n === undefined || isNaN(n)) return "Liên hệ";
    return Math.round(Number(n)).toLocaleString("vi-VN") + "đ";
  }

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function showToast(msg) {
    toastEl.textContent = msg;
    toastEl.classList.remove("hidden");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => toastEl.classList.add("hidden"), 2800);
  }

  function updateWishlistBadge() {
    if (wishlist.size > 0) {
      wishlistBadge.textContent = String(wishlist.size);
      wishlistBadge.classList.remove("hidden");
    } else {
      wishlistBadge.classList.add("hidden");
    }
  }

  function logEvent(productId, eventType) {
    apiFetch("/api/events", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: sessionId, product_id: productId, event_type: eventType }),
    })
      .then(() => loadForYouRecommendations())
      .catch(() => {});
  }

  function toggleWishlist(pid) {
    if (wishlist.has(pid)) {
      wishlist.delete(pid);
      showToast("Đã bỏ khỏi danh sách yêu thích.");
    } else {
      wishlist.add(pid);
      logEvent(pid, "wishlist");
      showToast("Đã lưu vào sản phẩm yêu thích ♥");
    }
    localStorage.setItem(WISHLIST_KEY, JSON.stringify([...wishlist]));
    updateWishlistBadge();
  }

  // ---------- Safe Markdown Renderer ----------
  function renderMarkdown(md) {
    const lines = String(md || "").split("\n");
    let html = "";
    let inUl = false;
    let inOl = false;
    let inTable = false;

    const closeLists = () => {
      if (inUl) { html += "</ul>"; inUl = false; }
      if (inOl) { html += "</ol>"; inOl = false; }
    };
    const closeTable = () => {
      if (inTable) { html += "</tbody></table>"; inTable = false; }
    };
    const inlineFmt = (s) => {
      let out = escapeHtml(s);
      out = out.replace(/`([^`]+)`/g, "<code>$1</code>");
      out = out.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
      out = out.replace(/\*([^*]+)\*/g, "<em>$1</em>");
      return out;
    };

    for (const raw of lines) {
      const trimmed = raw.trim();
      if (!trimmed) { closeLists(); closeTable(); continue; }
      if (trimmed.startsWith("|") && trimmed.endsWith("|")) {
        closeLists();
        const cells = trimmed.slice(1, -1).split("|").map((c) => c.trim());
        if (cells.every((c) => /^:?-+:?$/.test(c))) continue;
        if (!inTable) {
          html += "<table><thead><tr>" + cells.map((c) => `<th>${inlineFmt(c)}</th>`).join("") + "</tr></thead><tbody>";
          inTable = true;
        } else {
          html += "<tr>" + cells.map((c) => `<td>${inlineFmt(c)}</td>`).join("") + "</tr>";
        }
        continue;
      }
      closeTable();
      if (trimmed === "---" || trimmed === "***") {
        closeLists();
        html += `<hr style="border:none;border-top:1px solid #eceef2;margin:8px 0" />`;
        continue;
      }
      if (/^#{1,4}\s+/.test(trimmed)) {
        closeLists();
        const headingText = trimmed.replace(/^#{1,4}\s+/, "");
        html += `<div style="font-weight:800;font-size:13.5px;margin:8px 0 4px;color:#14171f">${inlineFmt(headingText)}</div>`;
        continue;
      }
      if (/^[-*•]\s+/.test(trimmed)) {
        if (inOl) { html += "</ol>"; inOl = false; }
        if (!inUl) { html += "<ul>"; inUl = true; }
        html += `<li>${inlineFmt(trimmed.replace(/^[-*•]\s+/, ""))}</li>`;
        continue;
      }
      if (/^\d+\.\s+/.test(trimmed)) {
        if (inUl) { html += "</ul>"; inUl = false; }
        if (!inOl) { html += "<ol>"; inOl = true; }
        html += `<li>${inlineFmt(trimmed.replace(/^\d+\.\s+/, ""))}</li>`;
        continue;
      }
      closeLists();
      html += `<p>${inlineFmt(trimmed)}</p>`;
    }
    closeLists();
    closeTable();
    return html;
  }

  // ---------- Hero Bento & Popular Categories ----------
  function renderHeroSlide(idx) {
    if (!state.heroSlides.length) return;
    state.activeHeroIdx = idx % state.heroSlides.length;
    const s = state.heroSlides[state.activeHeroIdx];
    document.getElementById("heroBadge").textContent = s.badge;
    document.getElementById("heroTitle").textContent = s.title;
    document.getElementById("heroSubtitle").textContent = s.subtitle;
    const primaryBtn = document.getElementById("heroPrimaryCta");
    primaryBtn.textContent = `${s.cta_label} →`;
    primaryBtn.onclick = () => selectCategory(s.target_category, true);

    const imgEl = document.getElementById("heroProductImg");
    if (s.product && s.product.image_url) {
      imgEl.src = s.product.image_url;
      imgEl.alt = s.product.name;
      imgEl.style.cursor = "pointer";
      imgEl.onclick = () => openProductModal(s.product.product_id);
    }

    const dotsWrap = document.getElementById("heroDots");
    dotsWrap.innerHTML = "";
    state.heroSlides.forEach((_, i) => {
      const d = document.createElement("button");
      d.type = "button";
      d.className = "hero-dot" + (i === state.activeHeroIdx ? " active" : "");
      d.addEventListener("click", () => {
        renderHeroSlide(i);
        resetHeroAutoplay();
      });
      dotsWrap.appendChild(d);
    });
  }

  function resetHeroAutoplay() {
    clearInterval(heroTimer);
    heroTimer = setInterval(() => {
      if (state.heroSlides.length > 1) renderHeroSlide(state.activeHeroIdx + 1);
    }, 6000);
  }

  async function loadStorefront() {
    const resp = await apiFetch("/api/storefront");
    if (!resp.ok) return;
    const data = await resp.json();

    state.heroSlides = data.hero_slides || [];
    if (state.heroSlides.length) {
      renderHeroSlide(0);
      resetHeroAutoplay();
    }

    // Promo side cards
    if (data.promo_top) {
      document.getElementById("promoTopTitle").textContent = data.promo_top.title;
      document.getElementById("promoTopSub").textContent = data.promo_top.subtitle;
      if (data.promo_top.product) document.getElementById("promoTopImg").src = data.promo_top.product.image_url;
      document.getElementById("promoTopCard").onclick = () => selectCategory(data.promo_top.target_category, true);
    }
    if (data.promo_bottom) {
      document.getElementById("promoBottomTitle").textContent = data.promo_bottom.title;
      document.getElementById("promoBottomSub").textContent = data.promo_bottom.subtitle;
      if (data.promo_bottom.product) document.getElementById("promoBottomImg").src = data.promo_bottom.product.image_url;
      document.getElementById("promoBottomCard").onclick = () => selectCategory(data.promo_bottom.target_category, true);
    }

    // Popular 4 category pastel cards
    const popGrid = document.getElementById("popularCatGrid");
    popGrid.innerHTML = "";
    (data.popular_categories || []).forEach((pc) => {
      const card = document.createElement("div");
      card.className = `pop-cat-card tone-${pc.tone}`;
      card.innerHTML = `
        <span class="pop-badge">${escapeHtml(pc.badge)}</span>
        <img class="pop-cat-img" src="${escapeHtml(pc.image_url)}" alt="${escapeHtml(pc.title)}" loading="lazy" />
        <div class="pop-cat-title">${escapeHtml(pc.title)}</div>
        <div class="pop-cat-count">${pc.count}+ sản phẩm</div>
      `;
      card.addEventListener("click", () => selectCategory(pc.category, true));
      popGrid.appendChild(card);
    });
  }

  // ---------- Health, Sidebar Categories & Color Palette ----------
  async function loadHealth() {
    const resp = await apiFetch("/api/health");
    if (!resp.ok) return;
    const h = await resp.json();
    const cat = h.catalog || {};
    const cs = cat.color_sources || {};

    const statusTag = document.getElementById("llmStatusTag");
    const modeLabel = document.getElementById("copilotModeLabel");
    statusTag.textContent = "Đang hoạt động";
    statusTag.className = "status-chip";
    modeLabel.textContent = "● Trực tuyến · Sẵn sàng tư vấn";

    document.getElementById("statsPopoverGrid").innerHTML = `
      <div class="mini-stat"><strong>${cat.total_products || 0}</strong><span>Sản phẩm chính hãng</span></div>
      <div class="mini-stat"><strong>${cat.total_variants || 0}</strong><span>Biến thể màu &amp; size</span></div>
      <div class="mini-stat"><strong>${cat.total_reviews || 0}</strong><span>Đánh giá người mua</span></div>
      <div class="mini-stat"><strong>${(cat.categories || []).length}</strong><span>Ngành hàng đa dạng</span></div>
    `;

    // Populate left sidebar categories + top header dropdown
    sidebarCategoryList.innerHTML = "";
    headerCategorySelect.innerHTML = `<option value="">Tất cả danh mục (${cat.total_products || 0})</option>`;

    const addCatRow = (catName, count, icon) => {
      const li = document.createElement("li");
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "cat-menu-btn" + (state.category === catName ? " active" : "");
      btn.dataset.cat = catName;
      btn.innerHTML = `
        <span class="cat-menu-left"><span>${icon}</span><span>${escapeHtml(catName || "Tất cả sản phẩm")}</span></span>
        <span class="cat-menu-count">${count}</span>
      `;
      btn.addEventListener("click", () => selectCategory(catName, true));
      li.appendChild(btn);
      sidebarCategoryList.appendChild(li);
    };

    addCatRow("", cat.total_products || 0, "🛍️");
    (cat.categories || []).forEach((c) => {
      addCatRow(c.category, c.count, CATEGORY_ICONS[c.category] || "📦");
      const opt = document.createElement("option");
      opt.value = c.category;
      opt.textContent = `${c.category} (${c.count})`;
      headerCategorySelect.appendChild(opt);
    });
  }

  function updateViewLayout(pushUrl = false) {
    const isSearchView =
      state.view === "search" ||
      Boolean(state.q || state.category || state.color || state.min_price || state.max_price);
    state.view = isSearchView ? "search" : "home";

    homeSections.classList.toggle("hidden", isSearchView);
    searchResultsHeader.classList.toggle("hidden", !isSearchView);

    if (isSearchView) {
      if (state.q && state.category) {
        searchBreadcrumb.textContent = `Trang chủ / ${state.category} / Tìm kiếm "${state.q}"`;
        searchPageTitle.textContent = `Kết quả cho "${state.q}"`;
      } else if (state.q) {
        searchBreadcrumb.textContent = `Trang chủ / Tìm kiếm / "${state.q}"`;
        searchPageTitle.textContent = `Kết quả tìm kiếm: "${state.q}"`;
      } else if (state.category) {
        searchBreadcrumb.textContent = `Trang chủ / Danh mục / ${state.category}`;
        searchPageTitle.textContent = state.category;
      } else {
        searchBreadcrumb.textContent = "Trang chủ / Tất cả sản phẩm";
        searchPageTitle.textContent = "Tất cả sản phẩm";
      }
    }

    if (pushUrl) {
      const params = new URLSearchParams();
      if (state.q) params.set("q", state.q);
      if (state.category) params.set("category", state.category);
      if (state.min_price) params.set("min_price", state.min_price);
      if (state.max_price) params.set("max_price", state.max_price);
      if (state.view === "search" && !params.toString()) params.set("view", "all");
      const targetUrl = params.toString() ? `/?${params.toString()}` : "/";
      if (window.location.pathname + window.location.search !== targetUrl) {
        window.history.pushState({ ...state }, "", targetUrl);
      }
    }
  }

  function goToHome(pushUrl = true) {
    state.view = "home";
    state.q = "";
    state.category = "";
    state.color = "";
    state.min_price = "";
    state.max_price = "";
    globalSearchInput.value = "";
    headerCategorySelect.value = "";
    document.querySelectorAll(".price-pill").forEach((p, idx) => p.classList.toggle("active", idx === 0));
    searchMatchNotice.classList.add("hidden");
    updateViewLayout(pushUrl);
    syncFilterUI();
    fetchCatalog(true);
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  function selectCategory(catName, enterSearchView = true) {
    state.category = catName || "";
    headerCategorySelect.value = state.category;
    state.view = enterSearchView && (state.category || state.q || state.min_price || state.max_price) ? "search" : "home";
    updateViewLayout(true);
    syncFilterUI();
    fetchCatalog(true);
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  function syncFilterUI() {
    sidebarCategoryList.querySelectorAll(".cat-menu-btn").forEach((b) => {
      b.classList.toggle("active", (b.dataset.cat || "") === state.category);
    });

    // Active filter tags
    activeFiltersRow.innerHTML = "";
    const tags = [];
    if (state.q) tags.push({ label: `Từ khóa: "${state.q}"`, clear: () => { state.q = ""; globalSearchInput.value = ""; } });
    if (state.category) tags.push({ label: `Ngành: ${state.category}`, clear: () => { state.category = ""; headerCategorySelect.value = ""; } });
    if (state.color) tags.push({ label: `Màu: ${state.color}`, clear: () => { state.color = ""; } });
    if (state.min_price || state.max_price) {
      const pTxt = state.min_price && state.max_price
        ? `${formatVnd(state.min_price)} – ${formatVnd(state.max_price)}`
        : state.max_price ? `Dưới ${formatVnd(state.max_price)}` : `Trên ${formatVnd(state.min_price)}`;
      tags.push({
        label: `Giá: ${pTxt}`,
        clear: () => {
          state.min_price = "";
          state.max_price = "";
          document.querySelectorAll(".price-pill").forEach((p, idx) => p.classList.toggle("active", idx === 0));
        },
      });
    }

    if (!tags.length) {
      activeFiltersRow.classList.add("hidden");
    } else {
      activeFiltersRow.classList.remove("hidden");
      tags.forEach((t) => {
        const el = document.createElement("span");
        el.className = "filter-tag";
        el.innerHTML = `${escapeHtml(t.label)} <button type="button">×</button>`;
        el.querySelector("button").addEventListener("click", () => {
          t.clear();
          if (!state.q && !state.category && !state.color && !state.min_price && !state.max_price) {
            state.view = "home";
          }
          updateViewLayout(true);
          syncFilterUI();
          fetchCatalog(true);
        });
        activeFiltersRow.appendChild(el);
      });
    }
  }

  // ---------- Live Storefront Product Cards ----------
  function createStorefrontCard(prod) {
    const card = document.createElement("article");
    card.className = "product-card";

    const swatches = prod.color_swatches || [];
    let selectedColor = prod.matched_color || (swatches[0] ? swatches[0].color : null);
    let selectedVariantId = swatches[0] ? swatches[0].variant_id : "";
    if (prod.matched_color && swatches.length) {
      const found = swatches.find((s) => s.color === prod.matched_color);
      if (found) { selectedColor = found.color; selectedVariantId = found.variant_id || ""; }
    }

    const isSaved = wishlist.has(prod.product_id);
    const discountHtml = prod.discount_rate > 0 ? `<span class="p-discount">-${prod.discount_rate}%</span>` : "";
    const oldPriceHtml = prod.original_price > prod.price ? `<span class="p-old-price">${formatVnd(prod.original_price)}</span>` : "";
    const reasonHtml = prod.rec_reason ? `<div class="p-rec-reason" title="${escapeHtml(prod.rec_reason)}">${escapeHtml(prod.rec_reason)}</div>` : "";
    const ratingHtml = prod.review_count > 0
      ? `<span class="star">★ ${Number(prod.rating || 0).toFixed(1)}</span> <span>(${prod.review_count}) · Bán ${prod.sold_count || 0}</span>`
      : `<span style="color:#94a3b8">Chưa có đánh giá · Bán ${prod.sold_count || 0}</span>`;

    card.innerHTML = `
      <div class="p-media">
        <div class="p-badge-left">${discountHtml}</div>
        <button type="button" class="p-wish-btn ${isSaved ? "saved" : ""}" title="Lưu yêu thích">${isSaved ? "♥" : "♡"}</button>
        <img class="p-img" src="${escapeHtml(prod.image_url)}" alt="${escapeHtml(prod.name)}" loading="lazy" />
      </div>
      <div class="p-body">
        <div class="p-brand">${escapeHtml(prod.brand || prod.category)}</div>
        <div class="p-name" title="${escapeHtml(prod.name)}">${escapeHtml(prod.name)}</div>
        ${reasonHtml}
        <div class="p-price-row">
          <span class="p-price">${formatVnd(prod.price)}</span>
          ${oldPriceHtml}
        </div>
        <div class="p-rating">${ratingHtml}</div>
        <div class="p-swatches"></div>
        <div class="p-actions">
          <button type="button" class="btn-card-soft btn-detail">Chi tiết</button>
          <button type="button" class="btn-card-soft btn-ask-ai" title="Hỏi Trợ lý chatbot về sản phẩm này">🤖 Hỏi</button>
          <button type="button" class="btn-card-orange btn-add">+ Giỏ</button>
        </div>
      </div>
    `;

    const imgEl = card.querySelector(".p-img");
    const priceEl = card.querySelector(".p-price");
    const swatchWrap = card.querySelector(".p-swatches");

    if (swatches.length) {
      swatches.slice(0, 4).forEach((sw) => {
        const b = document.createElement("button");
        b.type = "button";
        b.className = "swatch-chip" + (sw.color === selectedColor ? " active" : "");
        b.innerHTML = `<span class="swatch-dot" style="background:${escapeHtml(sw.hex)}"></span><span>${escapeHtml(sw.color)}</span>`;
        b.addEventListener("click", () => {
          selectedColor = sw.color;
          selectedVariantId = sw.variant_id || "";
          if (sw.image_url) imgEl.src = sw.image_url;
          if (sw.price) priceEl.textContent = formatVnd(sw.price);
          swatchWrap.querySelectorAll(".swatch-chip").forEach((x) => x.classList.remove("active"));
          b.classList.add("active");
        });
        swatchWrap.appendChild(b);
      });
      if (swatches.length > 4) {
        const more = document.createElement("span");
        more.style.cssText = "font-size:10.5px;color:#7c8594;font-weight:600";
        more.textContent = `+${swatches.length - 4}`;
        swatchWrap.appendChild(more);
      }
    } else {
      swatchWrap.innerHTML = `<span style="font-size:10.5px;color:#94a3b8">Không phân loại màu</span>`;
    }

    const wishBtn = card.querySelector(".p-wish-btn");
    wishBtn.addEventListener("click", () => {
      toggleWishlist(prod.product_id);
      const nowSaved = wishlist.has(prod.product_id);
      wishBtn.classList.toggle("saved", nowSaved);
      wishBtn.textContent = nowSaved ? "♥" : "♡";
    });

    card.querySelector(".p-name").addEventListener("click", () => openProductModal(prod.product_id));
    card.querySelector(".btn-detail").addEventListener("click", () => openProductModal(prod.product_id));
    card.querySelector(".btn-ask-ai").addEventListener("click", () => {
      openCopilot(true);
      sendChatMessage(`Cho mình hỏi chi tiết màu sắc và ưu nhược điểm của sản phẩm "${prod.name}" (mã ${prod.product_id})`);
    });
    card.querySelector(".btn-add").addEventListener("click", () => {
      addToCartDirect({
        product_id: prod.product_id,
        color: prod.color_source === "none" ? null : selectedColor,
        variant_id: selectedVariantId || null,
        quantity: 1,
      });
    });

    return card;
  }

  async function fetchCatalog(reset = true) {
    if (reset) {
      state.offset = 0;
      catalogGrid.innerHTML = `<div style="grid-column:1/-1;text-align:center;padding:36px;color:#7c8594">Đang tìm kiếm sản phẩm...</div>`;
    }
    const params = new URLSearchParams();
    if (state.q) params.set("q", state.q);
    if (state.category) params.set("category", state.category);
    if (state.color) params.set("color", state.color);
    if (state.min_price) params.set("min_price", state.min_price);
    if (state.max_price) params.set("max_price", state.max_price);
    params.set("sort_by", state.sort_by);
    params.set("limit", String(state.limit));
    params.set("offset", String(state.offset));

    const resp = await apiFetch(`/api/catalog?${params.toString()}`);
    if (!resp.ok) return;
    const data = await resp.json();
    state.total_matched = data.total_matched || 0;

    if (reset) catalogGrid.innerHTML = "";
    const items = data.items || [];

    if (state.view === "search") {
      catalogHeading.textContent = "Danh sách sản phẩm";
      catalogSubhead.textContent = `Hiển thị ${Math.min(state.offset + items.length, state.total_matched)} / ${state.total_matched} sản phẩm`;
      searchPageMeta.textContent = `Tìm thấy ${state.total_matched} sản phẩm phù hợp`;
      if (data.notice && (data.match_quality === "partial_related" || data.match_quality === "none")) {
        searchMatchNotice.textContent = data.notice;
        searchMatchNotice.classList.remove("hidden");
      } else {
        searchMatchNotice.classList.add("hidden");
      }
    } else {
      catalogHeading.textContent = "Sản phẩm nổi bật";
      catalogSubhead.textContent = `Khám phá ${state.total_matched} sản phẩm chính hãng`;
      searchMatchNotice.classList.add("hidden");
    }

    if (!items.length && reset) {
      catalogGrid.innerHTML = `
        <div style="grid-column:1/-1;text-align:center;padding:42px;background:#fafbfc;border-radius:18px;border:1px solid #eceef2">
          <p style="font-weight:700;margin-bottom:6px">Không tìm thấy sản phẩm khớp đúng bộ lọc</p>
          <p style="font-size:13px;color:#7c8594">Thử bỏ bớt bộ lọc hoặc hỏi 🤖 Trợ lý chatbot để tìm mẫu tương đương nhé!</p>
        </div>
      `;
      loadMoreBtn.classList.add("hidden");
      return;
    }

    items.forEach((p) => catalogGrid.appendChild(createStorefrontCard(p)));
    state.offset += items.length;
    loadMoreBtn.classList.toggle("hidden", state.offset >= state.total_matched);
  }

  // ---------- AI Shopping Copilot ----------
  function openCopilot(open = true) {
    state.copilotOpen = open;
    copilotPanel.classList.toggle("hidden", !open);
    floatingAiBtn.classList.toggle("hidden", open);
    if (!open && state.copilotDocked) {
      state.copilotDocked = false;
      pageRoot.classList.remove("copilot-docked");
    }
    if (open) setTimeout(() => chatInput.focus(), 120);
  }

  function toggleDockCopilot() {
    state.copilotDocked = !state.copilotDocked;
    pageRoot.classList.toggle("copilot-docked", state.copilotDocked);
    showToast(state.copilotDocked ? "Đã ghim Trợ lý chatbot song song 2 cột" : "Đã chuyển về chế độ nổi");
  }

  function buildChatMiniCards(products) {
    const stack = document.createElement("div");
    stack.className = "chat-cards-stack";

    products.forEach((prod, idx) => {
      const card = document.createElement("div");
      card.className = "chat-mini-card";

      const swatches = prod.color_swatches || [];
      let selColor = prod.matched_color || (swatches[0] ? swatches[0].color : null);
      let selVarId = swatches[0] ? swatches[0].variant_id : "";
      if (prod.matched_color && swatches.length) {
        const found = swatches.find((s) => s.color === prod.matched_color);
        if (found) { selColor = found.color; selVarId = found.variant_id || ""; }
      }

      const recReasonTag = prod.rec_reason
        ? `<div class="p-rec-reason" style="margin-top:2px">${escapeHtml(prod.rec_reason)}</div>`
        : "";

      card.innerHTML = `
        <img class="cm-img" src="${escapeHtml(prod.image_url)}" alt="${escapeHtml(prod.name)}" />
        <div class="chat-mini-info">
          <div style="display:flex;align-items:center;gap:5px">
            <span style="background:#14171f;color:#fff;font-size:10px;font-weight:800;padding:1px 6px;border-radius:999px">#${idx + 1}</span>
            <span style="font-size:11px;color:#7c8594">★ ${Number(prod.rating || 0).toFixed(1)} (${prod.review_count || 0})</span>
          </div>
          <div class="chat-mini-title">${escapeHtml(prod.name)}</div>
          ${recReasonTag}
          <div class="chat-mini-price">${formatVnd(prod.price)}</div>
          <div class="p-swatches cm-swatches"></div>
          <div class="chat-mini-actions">
            <button type="button" class="btn-card-soft cm-detail">Chi tiết &amp; Review</button>
            <button type="button" class="btn-card-orange cm-add">+ Giỏ</button>
          </div>
        </div>
      `;

      const imgEl = card.querySelector(".cm-img");
      const priceEl = card.querySelector(".chat-mini-price");
      const swWrap = card.querySelector(".cm-swatches");

      swatches.slice(0, 4).forEach((sw) => {
        const b = document.createElement("button");
        b.type = "button";
        b.className = "swatch-chip" + (sw.color === selColor ? " active" : "");
        b.innerHTML = `<span class="swatch-dot" style="background:${escapeHtml(sw.hex)}"></span><span>${escapeHtml(sw.color)}</span>`;
        b.addEventListener("click", () => {
          selColor = sw.color;
          selVarId = sw.variant_id || "";
          if (sw.image_url) imgEl.src = sw.image_url;
          if (sw.price) priceEl.textContent = formatVnd(sw.price);
          swWrap.querySelectorAll(".swatch-chip").forEach((x) => x.classList.remove("active"));
          b.classList.add("active");
        });
        swWrap.appendChild(b);
      });

      card.querySelector(".chat-mini-title").addEventListener("click", () => openProductModal(prod.product_id));
      card.querySelector(".cm-detail").addEventListener("click", () => openProductModal(prod.product_id));
      card.querySelector(".cm-add").addEventListener("click", () => {
        addToCartDirect({
          product_id: prod.product_id,
          color: prod.color_source === "none" ? null : selColor,
          variant_id: selVarId || null,
          quantity: 1,
        });
      });

      stack.appendChild(card);
    });
    return stack;
  }

  function appendChatMessage(role, text, extras = {}) {
    const row = document.createElement("div");
    row.className = `msg-row ${role}`;

    const bubble = document.createElement("div");
    bubble.className = "msg-bubble";
    bubble.innerHTML = role === "user" ? `<p>${escapeHtml(text)}</p>` : renderMarkdown(text);
    row.appendChild(bubble);

    if (extras.combo && extras.combo.found_within_budget) {
      const banner = document.createElement("div");
      banner.className = "combo-banner";
      banner.innerHTML = `
        <div><strong>🎁 Combo trong ngân sách ${escapeHtml(extras.combo.budget_formatted)}</strong> · Tổng <strong style="color:#ff6b2c">${escapeHtml(extras.combo.total_price_formatted)}</strong> (dư ${escapeHtml(extras.combo.remaining_formatted)})</div>
        <button type="button" class="btn-orange-pill btn-add-combo" style="padding:7px 14px;font-size:12px;width:fit-content">+ Thêm cả combo vào giỏ</button>
      `;
      banner.querySelector(".btn-add-combo").addEventListener("click", async () => {
        for (const item of extras.combo.items || []) {
          const sw = (item.color_swatches || [])[0];
          await addToCartDirect({
            product_id: item.product_id,
            color: item.matched_color || (sw ? sw.color : null),
            variant_id: sw ? sw.variant_id : null,
            quantity: 1,
          }, true);
        }
        showToast("Đã thêm toàn bộ combo vào giỏ hàng!");
      });
      row.appendChild(banner);
    }

    if (extras.products && extras.products.length) {
      row.appendChild(buildChatMiniCards(extras.products));
    }

    chatMessages.appendChild(row);
    chatMessages.scrollTop = chatMessages.scrollHeight;
  }

  async function sendChatMessage(message) {
    const trimmed = message.trim();
    if (!trimmed) return;
    if (!state.copilotOpen) openCopilot(true);
    appendChatMessage("user", trimmed);
    chatInput.value = "";
    sendBtn.disabled = true;

    const typing = document.createElement("div");
    typing.className = "msg-row assistant";
    typing.id = "typingInd";
    typing.innerHTML = `<div class="msg-bubble"><div class="typing-dots"><span></span><span></span><span></span></div></div>`;
    chatMessages.appendChild(typing);
    chatMessages.scrollTop = chatMessages.scrollHeight;

    try {
      const resp = await apiFetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ session_id: sessionId, message: trimmed }),
      });
      const data = await resp.json();
      typing.remove();
      appendChatMessage("assistant", data.reply || "Xin lỗi, có lỗi xảy ra.", {
        products: data.products,
        combo: data.combo,
      });
      if (data.cart) renderCart(data.cart);
      loadForYouRecommendations();
    } catch {
      typing.remove();
      appendChatMessage("assistant", "Không thể kết nối tới máy chủ ShopMind.");
    } finally {
      sendBtn.disabled = false;
      chatInput.focus();
    }
  }

  function showChatWelcome() {
    chatMessages.innerHTML = "";
    appendChatMessage(
      "assistant",
      "Chào bạn! Mình là **🤖 Trợ lý chatbot ShopMind**. Mình có thể tìm sản phẩm theo **màu sắc/giá**, kiểm tra biến thể còn hàng, tóm tắt **ưu & nhược điểm thật từ review 1–5★**, phối **combo theo ngân sách** và thêm đúng màu vào giỏ hàng giúp bạn!"
    );
  }

  // ---------- Cart Drawer ----------
  function renderCart(cart) {
    cartBadge.textContent = String(cart.total_quantity || 0);
    cartTotalAmount.textContent = formatVnd(cart.total_amount || 0);

    if (!cart.items || !cart.items.length) {
      cartItemsContainer.innerHTML = `<p style="color:#7c8594;text-align:center;margin-top:42px;font-size:13.5px">Giỏ hàng đang trống.<br/>Chọn màu trên thẻ sản phẩm hoặc nhờ 🤖 Trợ lý chatbot thêm giúp nhé!</p>`;
      return;
    }

    cartItemsContainer.innerHTML = "";
    cart.items.forEach((it) => {
      const el = document.createElement("div");
      el.className = "cart-item";
      const vLabel = [it.color ? `Màu: ${it.color}` : "", it.size ? `Size: ${it.size}` : ""].filter(Boolean).join(" · ");
      el.innerHTML = `
        <img src="${escapeHtml(it.image_url)}" alt="${escapeHtml(it.product_name)}" />
        <div class="cart-item-info">
          <div class="cart-item-name">${escapeHtml(it.product_name)}</div>
          ${vLabel ? `<div class="cart-item-variant">${escapeHtml(vLabel)}</div>` : ""}
          <div style="font-size:13.5px;font-weight:800;color:#ff6b2c">${formatVnd(it.subtotal)}</div>
          <div class="cart-item-controls">
            <div class="qty-box">
              <button class="qty-btn btn-dec">-</button>
              <span>${it.quantity}</span>
              <button class="qty-btn btn-inc">+</button>
            </div>
            <button class="btn-icon btn-del" style="font-size:12.5px;color:#dc2626">Xóa</button>
          </div>
        </div>
      `;
      el.querySelector(".btn-dec").addEventListener("click", () => updateCartQty(it.id, it.quantity - 1));
      el.querySelector(".btn-inc").addEventListener("click", () => updateCartQty(it.id, it.quantity + 1));
      el.querySelector(".btn-del").addEventListener("click", () => deleteCartItem(it.id));
      cartItemsContainer.appendChild(el);
    });
  }

  async function loadCart() {
    const resp = await apiFetch(`/api/cart/${encodeURIComponent(sessionId)}`);
    if (resp.ok) renderCart(await resp.json());
  }

  async function addToCartDirect(payload, silent = false) {
    const resp = await apiFetch(`/api/cart/${encodeURIComponent(sessionId)}/items`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await resp.json();
    if (data.success && data.cart) {
      renderCart(data.cart);
      loadForYouRecommendations();
      loadCartCrossSell();
      if (!silent) {
        const cTxt = data.added.color ? ` (${data.added.color})` : "";
        showToast(`Đã thêm ${data.added.product_name.slice(0, 34)}${cTxt} vào giỏ!`);
      }
    } else if (!silent) {
      showToast(data.error || "Vui lòng chọn biến thể màu/size trong Chi tiết.");
      if (data.needs_variant_selection) openProductModal(payload.product_id);
    }
  }

  async function updateCartQty(itemId, newQty) {
    const resp = await apiFetch(`/api/cart/${encodeURIComponent(sessionId)}/items/${itemId}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ quantity: Math.max(0, newQty) }),
    });
    const data = await resp.json();
    if (data.cart) renderCart(data.cart);
  }

  async function deleteCartItem(itemId) {
    const resp = await apiFetch(`/api/cart/${encodeURIComponent(sessionId)}/items/${itemId}`, { method: "DELETE" });
    const data = await resp.json();
    if (data.cart) renderCart(data.cart);
  }

  function openCart() {
    cartDrawer.classList.remove("hidden");
    cartOverlay.classList.remove("hidden");
    loadCartCrossSell();
  }
  function closeCart() { cartDrawer.classList.add("hidden"); cartOverlay.classList.add("hidden"); }

  // ---------- Recommendation Loaders (For-You, Similar, Cross-Sell) ----------
  async function loadForYouRecommendations() {
    const resp = await apiFetch(`/api/recommendations/for-you/${encodeURIComponent(sessionId)}?limit=4`);
    if (!resp.ok) return;
    const data = await resp.json();
    const items = data.items || [];
    forYouGrid.innerHTML = "";
    items.forEach((p) => forYouGrid.appendChild(createStorefrontCard(p)));

    if (data.is_cold_start) {
      forYouBadge.textContent = "";
      forYouBadge.className = "rec-mode-pill hidden";
    } else {
      forYouBadge.textContent = "● Cá nhân hóa theo phiên";
      forYouBadge.className = "rec-mode-pill personalized";
    }
  }

  async function loadCartCrossSell() {
    const resp = await apiFetch(`/api/recommendations/cross-sell/${encodeURIComponent(sessionId)}?limit=3`);
    if (!resp.ok) return;
    const data = await resp.json();
    const items = data.items || [];
    if (!items.length) {
      cartCrossSellBox.classList.add("hidden");
      return;
    }
    cartCrossSellBox.classList.remove("hidden");
    cartCrossSellList.innerHTML = "";
    items.forEach((p) => {
      const row = document.createElement("div");
      row.className = "cross-sell-row";
      row.innerHTML = `
        <img src="${escapeHtml(p.image_url)}" alt="${escapeHtml(p.name)}" />
        <div class="cross-sell-info">
          <div class="cross-sell-name" title="${escapeHtml(p.name)}">${escapeHtml(p.name)}</div>
          <div class="cross-sell-sub">${formatVnd(p.price)} · ${escapeHtml(p.rec_reason || p.category)}</div>
        </div>
        <button type="button" class="btn-card-orange btn-cs-add" style="padding:6px 10px">+ Thêm</button>
      `;
      row.querySelector(".btn-cs-add").addEventListener("click", () => {
        const sw = (p.color_swatches || [])[0];
        addToCartDirect({
          product_id: p.product_id,
          color: p.color_source === "none" ? null : (sw ? sw.color : null),
          variant_id: sw ? sw.variant_id : null,
          quantity: 1,
        });
      });
      cartCrossSellList.appendChild(row);
    });
  }

  // ---------- Product Detail & Balanced Reviews Modal ----------
  async function openProductModal(productId) {
    logEvent(productId, "view");
    modalOverlay.classList.remove("hidden");
    modalTitle.textContent = "Đang tải chi tiết sản phẩm...";
    modalBody.innerHTML = `<div style="padding:36px;text-align:center;color:#7c8594">Đang tải...</div>`;

    const resp = await apiFetch(`/api/products/${encodeURIComponent(productId)}`);
    if (!resp.ok) { modalBody.innerHTML = `<p>Không tìm thấy sản phẩm.</p>`; return; }
    const p = await resp.json();
    modalTitle.textContent = p.name;

    let selColor = (p.color_summary && p.color_summary[0]) ? p.color_summary[0].color : null;
    let selSize = (p.sizes && p.sizes[0]) ? p.sizes[0] : null;

    const srcBadge = p.color_source === "none"
      ? `<span style="font-size:11.5px;color:#64748b;background:#f1f5f9;padding:3px 9px;border-radius:999px">Không có phân loại màu</span>`
      : p.color_source === "vision_extracted"
        ? `<span style="font-size:11.5px;color:#475569;background:#f8fafc;padding:3px 9px;border-radius:999px">Màu tham khảo theo ảnh sản phẩm</span>`
        : `<span style="font-size:11.5px;color:#15803d;background:#ecfdf5;padding:3px 9px;border-radius:999px">✓ Phân loại màu chuẩn</span>`;

    const rev = p.reviews_summary || {};
    const posHtml = (rev.positive_reviews || []).length
      ? rev.positive_reviews.map((r) => `<div class="review-item"><strong>★ ${r.rating}</strong> ${r.variant_text ? `<span style="color:#7c8594">(${escapeHtml(r.variant_text)})</span>` : ""}<div>${escapeHtml(r.content)}</div></div>`).join("")
      : `<div class="review-item" style="color:#7c8594">Chưa có nhận xét 4–5★ lưu trữ.</div>`;
    const negHtml = (rev.critical_reviews || []).length
      ? rev.critical_reviews.map((r) => `<div class="review-item"><strong>★ ${r.rating}</strong> ${r.variant_text ? `<span style="color:#7c8594">(${escapeHtml(r.variant_text)})</span>` : ""}<div>${escapeHtml(r.content)}</div></div>`).join("")
      : `<div class="review-item" style="color:#7c8594">Chưa có nhận xét tiêu cực 1–3★ trong dữ liệu mẫu.</div>`;

    const specRows = Object.entries(p.specs || {})
      .slice(0, 12)
      .map(([k, v]) => `<tr><td>${escapeHtml(k)}</td><td>${escapeHtml(v)}</td></tr>`)
      .join("");

    modalBody.innerHTML = `
      <div class="modal-top">
        <img id="modalMainImg" class="modal-img" src="${escapeHtml(p.image_url)}" alt="${escapeHtml(p.name)}" />
        <div style="display:flex;flex-direction:column;gap:9px">
          <div style="font-size:12px;color:#7c8594">${escapeHtml(p.category)} · ${escapeHtml(p.brand || "Chính hãng")} · ${escapeHtml(p.shop_name)}</div>
          <div style="font-size:23px;font-weight:800;color:#ff6b2c" id="modalPrice">${formatVnd(p.price)}</div>
          <div style="font-size:13px">★ <strong>${p.rating}</strong> (${p.review_count} đánh giá · Đã bán ${p.sold_count})</div>
          <div>${srcBadge}</div>
          <div id="modalColorPicker"></div>
          <div id="modalSizePicker"></div>
          <div style="display:flex;gap:8px;margin-top:6px;flex-wrap:wrap">
            <button id="modalAddCartBtn" class="btn-orange-pill">+ Thêm vào giỏ hàng</button>
            <a href="${escapeHtml(p.product_url)}" target="_blank" rel="noopener" class="btn-outline-pill" style="text-decoration:none;padding:10px 16px">Xem trên Tiki ↗</a>
          </div>
        </div>
      </div>

      <div class="reviews-split">
        <div class="review-col">
          <h4 style="color:#15803d">👍 Đánh giá tích cực (4–5★)</h4>
          ${posHtml}
        </div>
        <div class="review-col">
          <h4 style="color:#c2410c">⚠️ Điểm cần lưu ý / chê (1–3★)</h4>
          ${negHtml}
        </div>
      </div>

      ${specRows ? `<div><h4 style="font-size:13.5px;margin-bottom:8px">Thông số kỹ thuật</h4><table class="spec-table">${specRows}</table></div>` : ""}

      <div id="modalSimilarWrap">
        <h4 style="font-size:13.5px;margin-bottom:8px">✨ Sản phẩm tương tự có thể bạn thích</h4>
        <div id="modalSimilarGrid" class="similar-grid"><div style="font-size:12px;color:#7c8594">Đang tìm sản phẩm tương tự...</div></div>
      </div>
    `;

    // Load Item-to-Item similar products asynchronously
    apiFetch(`/api/recommendations/similar/${encodeURIComponent(p.product_id)}?limit=4`)
      .then((r) => (r.ok ? r.json() : null))
      .then((simData) => {
        const simGrid = document.getElementById("modalSimilarGrid");
        if (!simGrid || !simData) return;
        const simItems = simData.items || [];
        if (!simItems.length) {
          document.getElementById("modalSimilarWrap").classList.add("hidden");
          return;
        }
        simGrid.innerHTML = "";
        simItems.forEach((sp) => {
          const sc = document.createElement("div");
          sc.className = "sim-card";
          sc.innerHTML = `
            <img src="${escapeHtml(sp.image_url)}" alt="${escapeHtml(sp.name)}" loading="lazy" />
            <div class="sim-card-name" title="${escapeHtml(sp.name)}">${escapeHtml(sp.name)}</div>
            <div class="sim-card-price">${formatVnd(sp.price)}</div>
            <div class="sim-card-reason">${escapeHtml(sp.rec_reason || sp.category)}</div>
          `;
          sc.addEventListener("click", () => openProductModal(sp.product_id));
          simGrid.appendChild(sc);
        });
      })
      .catch(() => {});

    const colorPicker = document.getElementById("modalColorPicker");
    if (p.color_summary && p.color_summary.length) {
      colorPicker.innerHTML = `<div style="font-size:12px;font-weight:700;margin-bottom:5px">Màu sắc:</div><div class="p-swatches" id="modalColorRow"></div>`;
      const row = document.getElementById("modalColorRow");
      p.color_summary.forEach((cs) => {
        const b = document.createElement("button");
        b.type = "button";
        b.className = "swatch-chip" + (cs.color === selColor ? " active" : "");
        b.innerHTML = `<span class="swatch-dot" style="background:${escapeHtml(cs.hex)}"></span><span>${escapeHtml(cs.color)}</span>`;
        b.addEventListener("click", () => {
          selColor = cs.color;
          if (cs.image_url) document.getElementById("modalMainImg").src = cs.image_url;
          if (cs.min_price) document.getElementById("modalPrice").textContent = formatVnd(cs.min_price);
          row.querySelectorAll(".swatch-chip").forEach((x) => x.classList.remove("active"));
          b.classList.add("active");
        });
        row.appendChild(b);
      });
    } else {
      colorPicker.innerHTML = `<div style="font-size:12px;color:#7c8594">Sản phẩm này không có phân loại màu sắc — vui lòng xem trực tiếp ảnh sản phẩm.</div>`;
    }

    const sizePicker = document.getElementById("modalSizePicker");
    if (p.sizes && p.sizes.length) {
      sizePicker.innerHTML = `<div style="font-size:12px;font-weight:700;margin-bottom:5px">Phân loại / Size:</div><div class="p-swatches" id="modalSizeRow"></div>`;
      const row = document.getElementById("modalSizeRow");
      p.sizes.slice(0, 12).forEach((sz) => {
        const b = document.createElement("button");
        b.type = "button";
        b.className = "swatch-chip" + (sz === selSize ? " active" : "");
        b.textContent = sz;
        b.addEventListener("click", () => {
          selSize = sz;
          row.querySelectorAll(".swatch-chip").forEach((x) => x.classList.remove("active"));
          b.classList.add("active");
        });
        row.appendChild(b);
      });
    }

    document.getElementById("modalAddCartBtn").addEventListener("click", async () => {
      await addToCartDirect({
        product_id: p.product_id,
        color: p.color_source === "none" ? null : selColor,
        size: selSize,
        quantity: 1,
      });
      modalOverlay.classList.add("hidden");
    });
  }

  // ---------- Event Wiring ----------
  globalSearchForm.addEventListener("submit", (e) => {
    e.preventDefault();
    state.q = globalSearchInput.value.trim();
    state.view = state.q || state.category || state.min_price || state.max_price ? "search" : "home";
    updateViewLayout(true);
    syncFilterUI();
    fetchCatalog(true);
    window.scrollTo({ top: 0, behavior: "smooth" });
  });

  document.getElementById("backToHomeBtn").addEventListener("click", () => goToHome(true));

  document.getElementById("askChatbotAboutSearchBtn").addEventListener("click", () => {
    const prompt = state.q
      ? `Tư vấn giúp mình về "${state.q}"${state.category ? ` trong ngành ${state.category}` : ""}`
      : `Gợi ý sản phẩm nổi bật trong ngành ${state.category || "cửa hàng"}`;
    openCopilot(true);
    sendChatMessage(prompt);
  });

  document.getElementById("askAiFromSearchBtn").addEventListener("click", () => {
    const q = globalSearchInput.value.trim();
    openCopilot(true);
    if (q) sendChatMessage(q);
  });

  headerCategorySelect.addEventListener("change", () => {
    selectCategory(headerCategorySelect.value, true);
  });

  document.querySelectorAll(".price-pill").forEach((pill) => {
    pill.addEventListener("click", () => {
      document.querySelectorAll(".price-pill").forEach((p) => p.classList.remove("active"));
      pill.classList.add("active");
      state.min_price = pill.dataset.min || "";
      state.max_price = pill.dataset.max || "";
      state.view = state.q || state.category || state.min_price || state.max_price ? "search" : "home";
      updateViewLayout(true);
      syncFilterUI();
      fetchCatalog(true);
      window.scrollTo({ top: 0, behavior: "smooth" });
    });
  });

  sortSelect.addEventListener("change", () => {
    state.sort_by = sortSelect.value;
    fetchCatalog(true);
  });

  loadMoreBtn.addEventListener("click", () => fetchCatalog(false));

  document.getElementById("seeAllCategoriesBtn").addEventListener("click", () => {
    state.view = "search";
    state.q = "";
    state.category = "";
    state.color = "";
    state.min_price = "";
    state.max_price = "";
    globalSearchInput.value = "";
    headerCategorySelect.value = "";
    document.querySelectorAll(".price-pill").forEach((p, idx) => p.classList.toggle("active", idx === 0));
    updateViewLayout(true);
    syncFilterUI();
    fetchCatalog(true);
    window.scrollTo({ top: 0, behavior: "smooth" });
  });

  document.getElementById("brandHomeBtn").addEventListener("click", (e) => {
    e.preventDefault();
    goToHome(true);
  });

  // Sync browser Back / Forward buttons cleanly between Home and Search Results view
  function applyUrlState() {
    const params = new URLSearchParams(window.location.search);
    state.q = params.get("q") || "";
    state.category = params.get("category") || "";
    state.min_price = params.get("min_price") || "";
    state.max_price = params.get("max_price") || "";
    const viewParam = params.get("view") || "";
    state.view = (state.q || state.category || state.min_price || state.max_price || viewParam === "all") ? "search" : "home";
    globalSearchInput.value = state.q;
    headerCategorySelect.value = state.category;
    updateViewLayout(false);
    syncFilterUI();
    fetchCatalog(true);
  }

  window.addEventListener("popstate", applyUrlState);

  // Copilot controls
  document.getElementById("toggleCopilotBtn").addEventListener("click", () => openCopilot(!state.copilotOpen));
  document.getElementById("heroAiCta").addEventListener("click", () => openCopilot(true));
  floatingAiBtn.addEventListener("click", () => openCopilot(true));
  document.getElementById("closeCopilotBtn").addEventListener("click", () => openCopilot(false));
  document.getElementById("dockCopilotBtn").addEventListener("click", toggleDockCopilot);

  document.getElementById("resetChatBtn").addEventListener("click", async () => {
    await apiFetch("/api/chat/reset", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: sessionId }),
    });
    showChatWelcome();
    showToast("Đã tạo cuộc hội thoại mới.");
  });

  chatForm.addEventListener("submit", (e) => {
    e.preventDefault();
    sendChatMessage(chatInput.value);
  });

  document.querySelectorAll(".mini-prompt").forEach((b) => {
    b.addEventListener("click", () => sendChatMessage(b.dataset.prompt));
  });

  // Stats popover
  document.getElementById("statsInfoBtn").addEventListener("click", (e) => {
    e.stopPropagation();
    statsPopover.classList.toggle("hidden");
  });
  document.addEventListener("click", (e) => {
    if (!statsPopover.contains(e.target)) statsPopover.classList.add("hidden");
  });

  // Wishlist quick notice
  document.getElementById("wishlistBtn").addEventListener("click", () => {
    showToast(wishlist.size ? `Bạn đang lưu ${wishlist.size} sản phẩm yêu thích ♥` : "Chưa có sản phẩm yêu thích nào.");
  });

  // Cart controls
  document.getElementById("openCartBtn").addEventListener("click", openCart);
  document.getElementById("closeCartBtn").addEventListener("click", closeCart);
  cartOverlay.addEventListener("click", closeCart);
  document.getElementById("clearCartBtn").addEventListener("click", async () => {
    const resp = await apiFetch(`/api/cart/${encodeURIComponent(sessionId)}`, { method: "DELETE" });
    const data = await resp.json();
    if (data.cart) renderCart(data.cart);
    showToast("Đã xóa sạch giỏ hàng.");
  });
  document.getElementById("checkoutDemoBtn").addEventListener("click", () => {
    showToast("Đặt hàng thành công (Demo ShopMind VN)!");
  });

  // Modal controls
  document.getElementById("closeModalBtn").addEventListener("click", () => modalOverlay.classList.add("hidden"));
  modalOverlay.addEventListener("click", (e) => { if (e.target === modalOverlay) modalOverlay.classList.add("hidden"); });

  // Refresh For-You button
  document.getElementById("refreshForYouBtn").addEventListener("click", () => {
    loadForYouRecommendations();
    showToast("Đã cập nhật gợi ý mới nhất cho bạn ✨");
  });

  // Bootstrap (with gentle auto-retry when Render Free backend wakes up from cold sleep)
  async function bootstrapApp(attempt = 1) {
    try {
      const h = await apiFetch("/api/health");
      if (!h.ok) throw new Error(`HTTP ${h.status}`);
      await loadHealth();
      headerCategorySelect.value = state.category;
      syncFilterUI();
      loadStorefront();
      loadForYouRecommendations();
      applyUrlState();
      loadCart();
    } catch {
      if (attempt === 1) {
        catalogSubhead.textContent = "Đang khởi động máy chủ AI (lần đầu ~20–30 giây)...";
        showToast("Máy chủ đang khởi động, vui lòng chờ vài giây...");
      }
      if (attempt < 15) {
        setTimeout(() => bootstrapApp(attempt + 1), 3000);
      } else {
        catalogSubhead.textContent = "Không thể kết nối máy chủ API. Vui lòng tải lại trang.";
      }
    }
  }

  updateWishlistBadge();
  showChatWelcome();
  bootstrapApp();
})();
