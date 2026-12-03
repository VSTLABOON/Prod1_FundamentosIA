/**
 * app.js
 * Logica interactiva del Compendio de Inteligencia Artificial.
 * 
 * Modulos implementados:
 * 1. Navegacion entre secciones principales (Antecedentes, Clasificacion, Glosario).
 * 2. Buscador global sincronizado con el Glosario de conceptos.
 * 3. Boton de concepto aleatorio integrado en la barra de herramientas.
 * 4. Visor Lightbox para ampliacion de infografias en alta definicion.
 * 5. Perspectiva 3D (3D Tilt) con iluminacion dinamica en tarjetas de conceptos.
 * 6. Ventana modal de ficha tecnica profunda con pestanas navegables.
 * 7. Alternador de tema claro / oscuro persistente en localStorage.
 * 
 * Sin uso de emojis ni elementos visuales distractores.
 */

document.addEventListener("DOMContentLoaded", () => {
  // Estado general de la aplicacion
  const state = {
    currentSection: "sectionAntecedentes",
    concepts: [],
    searchQuery: ""
  };

  // Referencias a elementos del DOM
  const dom = {
    // Navegacion principal
    topNavBar: document.getElementById("topNavBar"),
    navLinks: document.querySelectorAll(".nav-link-btn"),
    navMobileToggleBtn: document.getElementById("btnNavMobileToggle"),
    navMobileCurrentLabel: document.getElementById("navMobileCurrentLabel"),
    navDrawerBackdrop: document.getElementById("navDrawerBackdrop"),
    navDropdownBusqueda: document.getElementById("navDropdownBusqueda"),
    navBusquedaCaret: document.getElementById("btnNavBusquedaCaret"),
    sections: document.querySelectorAll(".main-page-section"),
    globalSearchInput: document.getElementById("globalSearchInput"),
    themeToggleBtn: document.getElementById("btnThemeToggle"),
    shuffleBtn: document.getElementById("btnShuffle"),
    // Lightbox
    lightboxModal: document.getElementById("lightboxModal"),
    lightboxImage: document.getElementById("lightboxImage"),
    lightboxCloseBtn: document.getElementById("lightboxCloseBtn"),
    // Glosario
    gridContainer: document.getElementById("conceptsGrid"),
    // Modal Concepto
    modalBackdrop: document.getElementById("conceptModal"),
    modalCloseBtn: document.getElementById("modalCloseBtn"),
    modalTitle: document.getElementById("modalTitle"),
    modalTitleEn: document.getElementById("modalTitleEn"),
    modalCategory: document.getElementById("modalCategory"),
    modalDifficulty: document.getElementById("modalDifficulty"),
    modalHeroImage: document.getElementById("modalHeroImage"),
    modalPlaceholder: document.getElementById("modalPlaceholder"),
    modalTabItems: document.querySelectorAll("#conceptModal .modal-tab-item"),
    modalTabContent: document.getElementById("modalTabContent")
  };

  let activeModalConcept = null;

  /* ==========================================================================
     1. GESTION DE TEMA (MODO CLARO / OSCURO)
     ========================================================================== */
  function initTheme() {
    const savedTheme = localStorage.getItem("ai_glossary_theme");
    if (savedTheme) {
      document.documentElement.setAttribute("data-theme", savedTheme);
    } else if (window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches) {
      document.documentElement.setAttribute("data-theme", "dark");
    } else {
      document.documentElement.setAttribute("data-theme", "light");
    }

    if (dom.themeToggleBtn) {
      dom.themeToggleBtn.addEventListener("click", () => {
        const current = document.documentElement.getAttribute("data-theme");
        const next = current === "dark" ? "light" : "dark";
        document.documentElement.setAttribute("data-theme", next);
        localStorage.setItem("ai_glossary_theme", next);
      });
    }

    // Sincronizar dinamicamente --nav-height con la altura real de la barra fija
    const topNavEl = document.getElementById("topNavBar");
    if (topNavEl) {
      const syncNavHeightVar = () => {
        const h = Math.ceil(topNavEl.getBoundingClientRect().height);
        if (h > 30) {
          document.documentElement.style.setProperty("--nav-height", `${h}px`);
        }
      };
      syncNavHeightVar();
      if (typeof ResizeObserver !== "undefined") {
        new ResizeObserver(syncNavHeightVar).observe(topNavEl);
      } else {
        window.addEventListener("resize", syncNavHeightVar);
      }
    }
  }

  /* ==========================================================================
     2. CONTROLADOR DE NAVEGACION POR SECCIONES Y ACCESO DIRECTO PRECISO
     ========================================================================== */
  let isProgrammaticScroll = false;
  let programmaticScrollTimer = null;

  // Sub-anclas de acceso directo dentro de la seccion de Busqueda (en orden del DOM)
  const SUB_ANCHORS = [
    { id: "searchVisualizerAnchor", hash: "#simulador-busqueda" },
    { id: "chatbotMLAnchor", hash: "#chatbot-ml" }
  ];

  function setNavDropdownOpen(isOpen) {
    if (!dom.navDropdownBusqueda) return;
    dom.navDropdownBusqueda.classList.toggle("open", isOpen);
    if (dom.navBusquedaCaret) {
      dom.navBusquedaCaret.setAttribute("aria-expanded", String(isOpen));
    }
  }

  function setNavDrawerOpen(isOpen) {
    if (!dom.topNavBar) return;
    dom.topNavBar.classList.toggle("drawer-open", isOpen);
    if (dom.navMobileToggleBtn) {
      dom.navMobileToggleBtn.setAttribute("aria-expanded", String(isOpen));
      dom.navMobileToggleBtn.setAttribute(
        "aria-label",
        isOpen ? "Cerrar menu de secciones" : "Abrir menu de secciones"
      );
    }
    if (dom.navDrawerBackdrop) {
      dom.navDrawerBackdrop.classList.toggle("open", isOpen);
      dom.navDrawerBackdrop.setAttribute("aria-hidden", String(!isOpen));
    }
  }

  function updateNavHighlight(targetSectionId, scrollTargetId = null) {
    let activeLabel = "";
    let hasActiveSearchSublink = false;

    dom.navLinks.forEach(link => {
      const isTarget = link.getAttribute("data-target") === targetSectionId;
      const linkScroll = link.getAttribute("data-scroll");
      const isActive = scrollTargetId
        ? (isTarget && linkScroll === scrollTargetId)
        : (isTarget && !linkScroll);
      link.classList.toggle("active", isActive);
      if (isActive) {
        activeLabel = link.getAttribute("data-label") || link.textContent.trim();
        if (targetSectionId === "sectionBusqueda" && linkScroll) {
          hasActiveSearchSublink = true;
        }
      }
    });

    if (dom.navDropdownBusqueda) {
      dom.navDropdownBusqueda.classList.toggle("has-active-child", hasActiveSearchSublink);
    }

    if (dom.navMobileCurrentLabel && activeLabel) {
      dom.navMobileCurrentLabel.textContent = activeLabel;
    }
  }

  function getPageScrollY() {
    return window.scrollY || document.documentElement.scrollTop || document.body.scrollTop || 0;
  }

  function scrollPageToY(targetY, useSmooth = true) {
    const y = Math.max(0, Math.round(targetY));
    window.scrollTo({
      top: y,
      behavior: useSmooth ? "smooth" : "auto"
    });
    if (!useSmooth) {
      if (document.scrollingElement) document.scrollingElement.scrollTop = y;
      document.documentElement.scrollTop = y;
      document.body.scrollTop = y;
    }
  }

  function getExactElementScrollTop(anchorEl) {
    const topNav = document.getElementById("topNavBar");
    const navHeight = topNav ? Math.ceil(topNav.getBoundingClientRect().height) : 60;
    const rect = anchorEl.getBoundingClientRect();
    return Math.max(0, Math.round(getPageScrollY() + rect.top - navHeight - 12));
  }

  function scrollToAnchorPrecise(scrollTargetIdOrEl, smooth = true) {
    const anchorEl = typeof scrollTargetIdOrEl === "string"
      ? document.getElementById(scrollTargetIdOrEl)
      : scrollTargetIdOrEl;
    if (!anchorEl) return;

    clearTimeout(programmaticScrollTimer);
    isProgrammaticScroll = true;

    const performScroll = (useSmooth) => {
      const exactTop = getExactElementScrollTop(anchorEl);
      scrollPageToY(exactTop, useSmooth);
    };

    requestAnimationFrame(() => {
      performScroll(smooth);

      // Re-verificacion de precision tras estabilizacion de layout movil/escritorio
      setTimeout(() => {
        const currentDiff = Math.abs(getPageScrollY() - getExactElementScrollTop(anchorEl));
        if (!smooth && currentDiff > 2) {
          performScroll(false);
        }
      }, 90);

      programmaticScrollTimer = setTimeout(() => {
        const finalDiff = Math.abs(getPageScrollY() - getExactElementScrollTop(anchorEl));
        if (finalDiff > 6) {
          performScroll(smooth);
        }
        isProgrammaticScroll = false;
      }, smooth ? 480 : 180);
    });
  }

  window.scrollPageToElement = function scrollPageToElement(targetEl, smooth = true) {
    scrollToAnchorPrecise(targetEl, smooth);
  };

  window.scrollPageToTop = function scrollPageToTop(smooth = true) {
    scrollPageToY(0, smooth);
  };

  function switchSection(targetSectionId, scrollTargetId = null, historyMode = "push") {
    const wasSameSection = state.currentSection === targetSectionId;
    state.currentSection = targetSectionId;

    updateNavHighlight(targetSectionId, scrollTargetId);

    // Actualizar visibilidad de secciones
    dom.sections.forEach(sec => {
      const isTarget = sec.id === targetSectionId;
      if (isTarget && scrollTargetId && !wasSameSection) {
        // Evitar desfase de coordenadas por transformacion CSS durante acceso directo
        sec.style.animation = "none";
        sec.offsetHeight; // Forzar reflow limpio
      } else if (isTarget && !wasSameSection) {
        sec.style.animation = "";
      }
      sec.classList.toggle("active", isTarget);
    });

    // Sincronizar hash de la URL preservando historial de boton Atras en movil
    const subAnchor = SUB_ANCHORS.find(a => a.id === scrollTargetId);
    const hashMap = {
      sectionAntecedentes: "antecedentes",
      sectionClasificacion: "clasificacion",
      sectionBusqueda: subAnchor ? subAnchor.hash.slice(1) : "busqueda",
      sectionMachineLearning: "machine-learning",
      sectionGlosario: "glosario",
      sectionEnsayo: "ensayo",
      sectionBrazo: "brazo-robotico"
    };
    if (hashMap[targetSectionId] && historyMode !== "none") {
      const nextHash = `#${hashMap[targetSectionId]}`;
      if (window.location.hash !== nextHash) {
        if (historyMode === "push") {
          history.pushState(null, "", nextHash);
        } else {
          history.replaceState(null, "", nextHash);
        }
      }
    }

    if (targetSectionId === "sectionGlosario") {
      renderGrid();
    }

    if (scrollTargetId) {
      scrollToAnchorPrecise(scrollTargetId, wasSameSection);
    } else {
      clearTimeout(programmaticScrollTimer);
      isProgrammaticScroll = true;
      scrollPageToY(0, wasSameSection);
      programmaticScrollTimer = setTimeout(() => {
        isProgrammaticScroll = false;
      }, wasSameSection ? 420 : 100);
    }
  }

  function initNavigation() {
    dom.navLinks.forEach(btn => {
      btn.addEventListener("click", () => {
        const target = btn.getAttribute("data-target");
        const scrollId = btn.getAttribute("data-scroll");
        setNavDropdownOpen(false);
        setNavDrawerOpen(false);
        switchSection(target, scrollId || null);
      });
    });

    if (dom.navBusquedaCaret) {
      dom.navBusquedaCaret.addEventListener("click", (e) => {
        e.stopPropagation();
        const willOpen = !dom.navDropdownBusqueda.classList.contains("open");
        setNavDropdownOpen(willOpen);
      });
    }

    if (dom.navMobileToggleBtn) {
      dom.navMobileToggleBtn.addEventListener("click", (e) => {
        e.stopPropagation();
        const willOpen = !dom.topNavBar.classList.contains("drawer-open");
        setNavDrawerOpen(willOpen);
      });
    }

    if (dom.navDrawerBackdrop) {
      dom.navDrawerBackdrop.addEventListener("click", () => {
        setNavDrawerOpen(false);
      });
    }

    document.addEventListener("click", (e) => {
      if (dom.navDropdownBusqueda && !dom.navDropdownBusqueda.contains(e.target)) {
        setNavDropdownOpen(false);
      }
    });

    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape") {
        setNavDropdownOpen(false);
        setNavDrawerOpen(false);
      }
    });

    window.addEventListener("resize", () => {
      if (window.innerWidth >= 1080) {
        setNavDrawerOpen(false);
      }
    }, { passive: true });

    // Sincronizacion automatica del boton activo en la barra al hacer scroll dentro de Busqueda
    // (Algoritmos de Busqueda -> Simulador Grafico -> Chatbot ML)
    let scrollTicking = false;
    window.addEventListener("scroll", () => {
      if (state.currentSection !== "sectionBusqueda" || isProgrammaticScroll) return;
      if (!scrollTicking) {
        requestAnimationFrame(() => {
          scrollTicking = false;
          if (state.currentSection !== "sectionBusqueda" || isProgrammaticScroll) return;
          const topNav = document.getElementById("topNavBar");
          const navHeight = topNav ? topNav.offsetHeight : 60;
          const threshold = navHeight + Math.min(220, window.innerHeight * 0.35);

          // El ultimo sub-ancla cuyo borde superior ya cruzo el umbral es la zona activa
          let activeAnchor = null;
          SUB_ANCHORS.forEach(a => {
            const el = document.getElementById(a.id);
            if (el && el.getBoundingClientRect().top <= threshold) {
              activeAnchor = a;
            }
          });

          const targetHash = activeAnchor ? activeAnchor.hash : "#busqueda";
          if (window.location.hash !== targetHash) {
            updateNavHighlight("sectionBusqueda", activeAnchor ? activeAnchor.id : null);
            history.replaceState(null, "", targetHash);
          }
        });
        scrollTicking = true;
      }
    }, { passive: true });

    function applyRouteFromHash(historyMode = "replace") {
      const hash = window.location.hash.toLowerCase();
      // Ignorar hashes internos del indice del ensayo cuando ya estamos en Ensayo
      if (hash.startsWith("#ensayo-")) {
        if (state.currentSection !== "sectionEnsayo") {
          switchSection("sectionEnsayo", null, "none");
        }
        const chapterEl = document.querySelector(hash);
        if (chapterEl) scrollToAnchorPrecise(chapterEl, true);
        return;
      }

      if (hash === "#clasificacion") {
        switchSection("sectionClasificacion", null, historyMode);
      } else if (hash === "#simulador-busqueda" || hash === "#simulador") {
        switchSection("sectionBusqueda", "searchVisualizerAnchor", historyMode);
      } else if (hash === "#chatbot-ml" || hash === "#chatbot") {
        switchSection("sectionBusqueda", "chatbotMLAnchor", historyMode);
      } else if (hash === "#busqueda" || hash === "#algoritmos-busqueda") {
        switchSection("sectionBusqueda", null, historyMode);
      } else if (hash === "#machine-learning" || hash === "#ml") {
        switchSection("sectionMachineLearning", null, historyMode);
      } else if (hash === "#glosario") {
        switchSection("sectionGlosario", null, historyMode);
      } else if (hash === "#ensayo") {
        switchSection("sectionEnsayo", null, historyMode);
      } else if (hash === "#brazo-robotico" || hash === "#brazo") {
        switchSection("sectionBrazo", null, historyMode);
      } else {
        switchSection("sectionAntecedentes", null, historyMode);
      }
    }

    window.addEventListener("hashchange", () => {
      setNavDropdownOpen(false);
      setNavDrawerOpen(false);
      applyRouteFromHash("none");
    });

    applyRouteFromHash("replace");
  }

  /* ==========================================================================
     3. BUSCADOR GLOBAL INTELIGENTE
     ========================================================================== */
  let searchDebounce = null;

  function handleSearchInput(query) {
    state.searchQuery = query.trim();

    // Al tipear, si no estamos en el Glosario, cambiar inmediatamente a el
    if (state.currentSection !== "sectionGlosario" && state.searchQuery.length > 0) {
      switchSection("sectionGlosario");
    }

    clearTimeout(searchDebounce);
    searchDebounce = setTimeout(() => {
      loadConcepts();
    }, 200);
  }

  if (dom.globalSearchInput) {
    dom.globalSearchInput.addEventListener("input", (e) => {
      handleSearchInput(e.target.value);
    });
  }

  /* ==========================================================================
     4. MODAL LIGHTBOX PARA AMPLIAR INFOGRAFIAS EN ALTA RESOLUCION
     ========================================================================== */
  function bindSafeBackdropClose(backdropEl, onClose, extraMatchFn = null) {
    if (!backdropEl) return;
    let pointerStartedOnBackdrop = false;
    const isBackdropTarget = (target) =>
      target === backdropEl || (typeof extraMatchFn === "function" && extraMatchFn(target));

    backdropEl.addEventListener("pointerdown", (e) => {
      pointerStartedOnBackdrop = isBackdropTarget(e.target);
    });
    backdropEl.addEventListener("click", (e) => {
      if (pointerStartedOnBackdrop && isBackdropTarget(e.target)) {
        onClose();
      }
      pointerStartedOnBackdrop = false;
    });
  }
  window.bindSafeBackdropClose = bindSafeBackdropClose;

  function syncGlobalModalLock() {
    const anyOpen = Boolean(document.querySelector(".modal-backdrop.open, .lightbox-backdrop.open"));
    const wasLocked = document.body.classList.contains("arm-modal-lock");

    if (anyOpen && !wasLocked) {
      const scrollbarW = Math.max(0, window.innerWidth - document.documentElement.clientWidth);
      document.documentElement.style.setProperty("--modal-scrollbar-comp", `${scrollbarW}px`);
    } else if (!anyOpen && wasLocked) {
      document.documentElement.style.removeProperty("--modal-scrollbar-comp");
    }

    document.documentElement.classList.toggle("arm-modal-lock", anyOpen);
    document.body.classList.toggle("arm-modal-lock", anyOpen);
    document.body.style.overflow = "";

    if (anyOpen !== wasLocked) {
      window.dispatchEvent(new CustomEvent("modalLockChange", { detail: { open: anyOpen } }));
    }
  }
  window.syncGlobalModalLock = syncGlobalModalLock;

  function openLightbox(imageSrc, imageAlt) {
    if (!dom.lightboxModal || !dom.lightboxImage) return;
    dom.lightboxImage.src = imageSrc;
    dom.lightboxImage.alt = imageAlt || "Infografia ampliada";
    dom.lightboxModal.classList.add("open");
    syncGlobalModalLock();
  }

  function closeLightbox() {
    if (!dom.lightboxModal) return;
    dom.lightboxModal.classList.remove("open");
    syncGlobalModalLock();
    if (dom.lightboxImage) dom.lightboxImage.src = "";
  }

  function initLightbox() {
    document.querySelectorAll(".zoomable-trigger, .btn-expand-lightbox").forEach(elem => {
      elem.addEventListener("click", (e) => {
        e.stopPropagation();
        const imgUrl = elem.getAttribute("data-img");
        const altText = elem.getAttribute("data-alt");
        if (imgUrl) {
          openLightbox(imgUrl, altText);
        }
      });
    });

    if (dom.lightboxCloseBtn) {
      dom.lightboxCloseBtn.addEventListener("click", closeLightbox);
    }

    if (dom.lightboxModal) {
      bindSafeBackdropClose(
        dom.lightboxModal,
        closeLightbox,
        (target) => target.classList && target.classList.contains("lightbox-scroll-area")
      );
    }

    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && dom.lightboxModal && dom.lightboxModal.classList.contains("open")) {
        closeLightbox();
      }
    });
  }

  /* ==========================================================================
     5. CARGA Y CONSULTA DE CONCEPTOS DEL GLOSARIO (API REST)
     ========================================================================== */
  async function loadConcepts() {
    try {
      const params = new URLSearchParams();
      if (state.searchQuery) {
        params.append("search", state.searchQuery);
      }

      const response = await fetch(`/api/concepts?${params.toString()}`);
      const result = await response.json();

      if (result.status === "success") {
        state.concepts = result.data;
        renderGrid();
      }
    } catch (error) {
      console.error("[API ERROR] No se pudieron cargar los conceptos:", error);
    }
  }

  /* ==========================================================================
     6. RENDERIZADO DIRECTO DE LA CUADRICULA Y PERSPECTIVA 3D TILT
     ========================================================================== */
  function renderGrid() {
    if (!dom.gridContainer) return;

    if (state.concepts.length === 0) {
      dom.gridContainer.innerHTML = `
        <div style="grid-column: 1 / -1; text-align: center; padding: 48px 20px; color: var(--ink-soft);">
          <p style="font-size: 1.25rem; font-family: 'Fraunces', serif; margin-bottom: 6px;">No se encontraron conceptos</p>
          <p style="font-size: 0.92rem;">Prueba modificando los criterios de busqueda.</p>
        </div>
      `;
      return;
    }

    dom.gridContainer.innerHTML = state.concepts.map(concept => {
      const isFav = concept.is_favorite === 1;
      const mediaHtml = concept.has_custom_image
        ? `<img class="card-image" src="${concept.image_url}" alt="${concept.title}" loading="lazy" onerror="this.style.display='none'; this.nextElementSibling.style.display='flex';" />
           <div class="card-placeholder-fallback" style="display:none;">
             <div class="placeholder-icon-wrap">
               <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><rect x="3" y="3" width="18" height="18" rx="2" ry="2"></rect><circle cx="8.5" cy="8.5" r="1.5"></circle><polyline points="21 15 16 10 5 21"></polyline></svg>
             </div>
             <span class="placeholder-label">${concept.category}</span>
           </div>`
        : `<div class="card-placeholder-fallback">
             <div class="placeholder-icon-wrap">
               <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"><circle cx="12" cy="12" r="10"></circle><path d="M12 16v-4M12 8h.01"></path></svg>
             </div>
             <span class="placeholder-label">${concept.category}</span>
           </div>`;

      const tagsHtml = concept.tags
        ? concept.tags.split(",").slice(0, 3).map(t => `<span class="tag-label">${t.trim()}</span>`).join("")
        : "";

      return `
        <article class="concept-card" data-id="${concept.id}" tabindex="0">
          <div class="card-glare"></div>
          <div class="card-media-wrapper">
            ${mediaHtml}
            <div class="card-floating-meta">
              <span class="category-badge">${concept.category}</span>
              <button class="btn-card-favorite ${isFav ? 'favorited' : ''}" data-id="${concept.id}" title="Marcar como favorito" aria-label="Favorito">
                <svg viewBox="0 0 24 24" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="12 2 15.09 8.26 22 9.27 17 14.14 18.18 21.02 12 17.77 5.82 21.02 7 14.14 2 9.27 8.91 8.26 12 2"></polygon></svg>
              </button>
            </div>
          </div>
          <div class="card-content">
            <div class="card-header-line">
              <h3 class="card-title">${concept.title}</h3>
              <span class="difficulty-pill ${concept.difficulty}">${concept.difficulty}</span>
            </div>
            <div class="card-title-en">${concept.title_en}</div>
            <p class="card-summary">${concept.short_desc}</p>
            <div class="card-footer">
              <div class="card-tags">${tagsHtml}</div>
              <span class="card-action-link">
                Ficha tecnica
                <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><line x1="5" y1="12" x2="19" y2="12"></line><polyline points="12 5 19 12 12 19"></polyline></svg>
              </span>
            </div>
          </div>
        </article>
      `;
    }).join("");

    attachCardInteractions();
  }

  function attachCardInteractions() {
    const cards = document.querySelectorAll(".concept-card");
    const isTouchDevice = window.matchMedia && window.matchMedia("(hover: none), (pointer: coarse)").matches;

    cards.forEach(card => {
      if (!isTouchDevice) {
        card.addEventListener("mousemove", (e) => {
          const rect = card.getBoundingClientRect();
          const mouseX = e.clientX - rect.left;
          const mouseY = e.clientY - rect.top;

          const rotateX = ((mouseY / rect.height) - 0.5) * -14;
          const rotateY = ((mouseX / rect.width) - 0.5) * 14;

          card.style.transform = `perspective(1000px) rotateX(${rotateX.toFixed(2)}deg) rotateY(${rotateY.toFixed(2)}deg) translateY(-4px)`;

          const glareX = (mouseX / rect.width) * 100;
          const glareY = (mouseY / rect.height) * 100;
          card.style.setProperty("--glare-x", `${glareX}%`);
          card.style.setProperty("--glare-y", `${glareY}%`);
        });

        card.addEventListener("mouseleave", () => {
          card.style.transform = "perspective(1000px) rotateX(0deg) rotateY(0deg) translateY(0px)";
        });
      }

      card.addEventListener("click", (e) => {
        if (e.target.closest(".btn-card-favorite")) return;
        const conceptId = parseInt(card.getAttribute("data-id"), 10);
        openModalForConcept(conceptId);
      });

      card.addEventListener("keydown", (e) => {
        if (e.key === "Enter") {
          const conceptId = parseInt(card.getAttribute("data-id"), 10);
          openModalForConcept(conceptId);
        }
      });
    });

    document.querySelectorAll(".btn-card-favorite").forEach(btn => {
      btn.addEventListener("click", async (e) => {
        e.stopPropagation();
        const conceptId = parseInt(btn.getAttribute("data-id"), 10);
        await toggleFavoriteState(conceptId, btn);
      });
    });
  }

  async function toggleFavoriteState(conceptId, buttonElement) {
    try {
      const response = await fetch(`/api/concepts/${conceptId}/favorite`, {
        method: "POST",
        headers: { "Content-Type": "application/json" }
      });
      const result = await response.json();
      if (result.status === "success") {
        const isFav = result.is_favorite;
        buttonElement.classList.toggle("favorited", isFav);

        const item = state.concepts.find(c => c.id === conceptId);
        if (item) item.is_favorite = isFav ? 1 : 0;
      }
    } catch (error) {
      console.error("[FAVORITE ERROR] No se pudo cambiar el estado:", error);
    }
  }

  /* ==========================================================================
     7. VENTANA MODAL (FICHA TECNICA PROFUNDA DEL CONCEPTO)
     ========================================================================== */
  function openModalForConcept(conceptId) {
    const concept = state.concepts.find(c => c.id === conceptId);
    if (!concept) return;

    activeModalConcept = concept;

    dom.modalTitle.textContent = concept.title;
    dom.modalTitleEn.textContent = concept.title_en;
    dom.modalCategory.textContent = concept.category;
    dom.modalDifficulty.textContent = concept.difficulty;
    dom.modalDifficulty.className = `difficulty-pill ${concept.difficulty}`;

    if (concept.has_custom_image) {
      dom.modalHeroImage.src = concept.image_url;
      dom.modalHeroImage.style.display = "block";
      dom.modalPlaceholder.style.display = "none";
    } else {
      dom.modalHeroImage.style.display = "none";
      dom.modalPlaceholder.style.display = "flex";
      dom.modalPlaceholder.querySelector(".placeholder-label").textContent = concept.category;
    }

    setActiveModalTab("definition");
    const modalBody = dom.modalBackdrop ? dom.modalBackdrop.querySelector(".modal-body") : null;
    if (modalBody) modalBody.scrollTop = 0;
    dom.modalBackdrop.classList.add("open");
    syncGlobalModalLock();
  }

  function closeModal() {
    dom.modalBackdrop.classList.remove("open");
    syncGlobalModalLock();
    activeModalConcept = null;
  }

  function setActiveModalTab(tabKey) {
    if (!activeModalConcept) return;

    dom.modalTabItems.forEach(item => {
      item.classList.toggle("active", item.getAttribute("data-tab") === tabKey);
    });

    let contentHtml = "";
    switch (tabKey) {
      case "definition":
        contentHtml = `
          <p style="font-size: 1.05rem; line-height: 1.7; margin-bottom: 14px;">
            ${activeModalConcept.full_definition}
          </p>
          <div style="margin-top: 16px; padding: 12px 16px; background: var(--bg-raised); border-radius: var(--radius-md); border-left: 3px solid var(--teal);">
            <strong style="color: var(--teal); display: block; margin-bottom: 4px; font-size: 0.82rem; text-transform: uppercase;">Resumen Ejecutivo</strong>
            <p style="margin: 0; font-size: 0.9rem; color: var(--ink-soft);">${activeModalConcept.short_desc}</p>
          </div>
        `;
        break;
      case "example":
        contentHtml = `
          <h4 style="font-size: 1.05rem; color: var(--gold); margin-bottom: 8px;">Aplicacion en el Mundo Real</h4>
          <p style="font-size: 0.98rem; line-height: 1.65; margin-bottom: 14px;">
            ${activeModalConcept.real_world_example}
          </p>
        `;
        break;
      case "technical":
        contentHtml = `
          <h4 style="font-size: 1.05rem; color: var(--ink); margin-bottom: 8px;">Formulacion y Mecanismo Tecnico</h4>
          <div class="technical-box">
            <code>${activeModalConcept.technical_detail}</code>
          </div>
        `;
        break;
      case "history":
        contentHtml = `
          <h4 style="font-size: 1.05rem; color: var(--ink); margin-bottom: 8px;">Hito Historico y Contexto</h4>
          <p style="font-size: 0.98rem; line-height: 1.65;">
            ${activeModalConcept.historical_milestone}
          </p>
        `;
        break;
    }

    dom.modalTabContent.innerHTML = contentHtml;
  }

  dom.modalTabItems.forEach(item => {
    item.addEventListener("click", () => {
      setActiveModalTab(item.getAttribute("data-tab"));
    });
  });

  if (dom.modalCloseBtn) dom.modalCloseBtn.addEventListener("click", closeModal);
  if (dom.modalBackdrop) {
    bindSafeBackdropClose(dom.modalBackdrop, closeModal);
  }

  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && dom.modalBackdrop.classList.contains("open")) {
      closeModal();
    }
  });

  /* ==========================================================================
     8. BOTON CONCEPTO ALEATORIO
     ========================================================================== */
  if (dom.shuffleBtn) {
    dom.shuffleBtn.addEventListener("click", () => {
      if (state.concepts.length === 0) return;
      const randomIndex = Math.floor(Math.random() * state.concepts.length);
      openModalForConcept(state.concepts[randomIndex].id);
    });
  }

  /* ==========================================================================
     9. SIMULADOR INTERACTIVO DE MACHINE LEARNING (INFERENCIA EN TIEMPO REAL)
     ========================================================================== */
  function initMachineLearningSimulator() {
    const elMonto = document.getElementById("simMonto");
    const elDistancia = document.getElementById("simDistancia");
    const elHora = document.getElementById("simHora");
    const elDispositivo = document.getElementById("simDispositivo");

    const valMonto = document.getElementById("simMontoValue");
    const valDistancia = document.getElementById("simDistanciaValue");
    const valHora = document.getElementById("simHoraValue");
    const valDispositivo = document.getElementById("simDispositivoValue");

    const elMathLogit = document.getElementById("simMathLogit");
    const elRiskText = document.getElementById("simRiskScoreText");
    const elRiskBar = document.getElementById("simRiskBar");
    const elVerdictCard = document.getElementById("simVerdictCard");
    const elVerdictTitle = document.getElementById("simVerdictTitle");
    const elVerdictText = document.getElementById("simVerdictText");

    if (!elMonto || !elDistancia || !elHora || !elDispositivo) return;

    function runInference() {
      const monto = parseFloat(elMonto.value) || 0;
      const distancia = parseFloat(elDistancia.value) || 0;
      const hora = parseInt(elHora.value, 10) || 0;
      const dispositivoNuevo = parseInt(elDispositivo.value, 10) === 1 ? 1 : 0;

      // Actualizar etiquetas de valores de entrada
      if (valMonto) valMonto.textContent = `$${monto.toLocaleString()} USD`;
      if (valDistancia) valDistancia.textContent = `${distancia.toLocaleString()} km`;

      let horaStr = `${hora.toString().padStart(2, "0")}:00 hrs`;
      const esMadrugada = hora >= 2 && hora <= 5;
      if (esMadrugada) {
        horaStr += " (Madrugada atipica)";
      } else if (hora >= 6 && hora <= 12) {
        horaStr += " (Manana)";
      } else if (hora >= 13 && hora <= 19) {
        horaStr += " (Tarde)";
      } else {
        horaStr += " (Noche)";
      }
      if (valHora) valHora.textContent = horaStr;
      if (valDispositivo) valDispositivo.textContent = dispositivoNuevo === 1 ? "Nuevo / Desconocido" : "Habitual del Cliente";

      // Parametros matematicos del modelo de Regresion Logistica entrenado
      const bias = -3.50;
      const wMonto = 0.00085;
      const wDistancia = 0.0022;
      const wHora = esMadrugada ? 1.35 : 0;
      const wDispositivo = dispositivoNuevo ? 1.65 : 0;

      // Calculo del Logit z
      const z = bias + (wMonto * monto) + (wDistancia * distancia) + wHora + wDispositivo;

      // Calculo de la funcion logistica (Sigmoide): P = 1 / (1 + e^(-z))
      const probability = 1 / (1 + Math.exp(-z));
      const percentage = probability * 100;

      // Actualizar representaciones matematicas en el DOM
      if (elMathLogit) {
        const signStr = z >= 0 ? `+${z.toFixed(2)}` : z.toFixed(2);
        elMathLogit.textContent = signStr;
      }
      if (elRiskText) {
        elRiskText.textContent = `${percentage.toFixed(1)}%`;
      }
      if (elRiskBar) {
        elRiskBar.style.width = `${Math.min(100, Math.max(3, percentage))}%`;
      }

      // Actualizar clases de alerta
      [elRiskText, elRiskBar, elVerdictCard].forEach(elem => {
        if (elem) elem.classList.remove("safe", "warning", "danger");
      });

      // Evaluacion del veredicto frente al umbral
      if (percentage < 30) {
        if (elRiskText) elRiskText.classList.add("safe");
        if (elRiskBar) elRiskBar.classList.add("safe");
        if (elVerdictCard) elVerdictCard.classList.add("safe");
        if (elVerdictTitle) elVerdictTitle.textContent = "TRANSACCION AUTORIZADA";
        if (elVerdictText) {
          elVerdictText.textContent = `El score de riesgo estimado (${percentage.toFixed(1)}%) es bajo y se mantiene dentro de los parametros normales. El modelo no detecta anomalias criticas en el patron transaccional.`;
        }
      } else if (percentage < 50) {
        if (elRiskText) elRiskText.classList.add("warning");
        if (elRiskBar) elRiskBar.classList.add("warning");
        if (elVerdictCard) elVerdictCard.classList.add("warning");
        if (elVerdictTitle) elVerdictTitle.textContent = "AUTORIZADA CON ALERTA PREVENTIVA";
        if (elVerdictText) {
          elVerdictText.textContent = `El score de riesgo estimado (${percentage.toFixed(1)}%) refleja sospecha moderada cercana al umbral de corte. Se autoriza la transaccion pero se despacha una solicitud de verificacion al dispositivo del usuario.`;
        }
      } else {
        if (elRiskText) elRiskText.classList.add("danger");
        if (elRiskBar) elRiskBar.classList.add("danger");
        if (elVerdictCard) elVerdictCard.classList.add("danger");
        if (elVerdictTitle) elVerdictTitle.textContent = "TRANSACCION BLOQUEADA (FRAUDE DETECTADO)";
        if (elVerdictText) {
          elVerdictText.textContent = `El score de riesgo estimado (${percentage.toFixed(1)}%) supera el umbral de decision del 50%. La conjuncion atipica de parametros dispara el protocolo de proteccion bancaria y deniega la operacion.`;
        }
      }
    }

    // Escuchar eventos en tiempo real
    [elMonto, elDistancia, elHora].forEach(input => {
      input.addEventListener("input", runInference);
    });
    elDispositivo.addEventListener("change", runInference);

    // Computo inicial
    runInference();
  }

  /* ==========================================================================
     10. INDICE INTERACTIVO DEL ENSAYO ACADEMICO
     ========================================================================== */
  function initEssayToc() {
    const tocLinks = document.querySelectorAll(".toc-nav-link");
    const chapters = document.querySelectorAll(".essay-chapter");

    tocLinks.forEach(link => {
      link.addEventListener("click", (e) => {
        const href = link.getAttribute("href");
        if (href && href.startsWith("#")) {
          e.preventDefault();
          const targetElem = document.querySelector(href);
          if (targetElem) {
            targetElem.scrollIntoView({ behavior: "smooth", block: "start" });
            history.replaceState(null, "", href);
          }
        }
      });
    });

    // Observer para resaltar la seccion activa en el indice durante el scroll
    if ("IntersectionObserver" in window && chapters.length > 0) {
      const observer = new IntersectionObserver((entries) => {
        entries.forEach(entry => {
          if (entry.isIntersecting) {
            const id = entry.target.id;
            tocLinks.forEach(l => {
              const matches = l.getAttribute("href") === `#${id}`;
              l.classList.toggle("active", matches);
            });
          }
        });
      }, {
        rootMargin: "-15% 0px -70% 0px"
      });

      chapters.forEach(ch => observer.observe(ch));
    }
  }

  /* ==========================================================================
     11. CHATBOT CLASIFICADOR Y ARGUMENTADOR (ML FOR KIDS - 4 ETIQUETAS)
     ========================================================================== */
  function initMLForKidsChatbot() {
    const form = document.getElementById("chatbotForm");
    const inputText = document.getElementById("chatbotInputText");
    const messagesViewport = document.getElementById("chatbotMessagesViewport");
    const btnClearChat = document.getElementById("btnClearChat");
    const presetChips = document.querySelectorAll(".chatbot-preset-chip");

    const btnOpenChatbotModal = document.getElementById("btnOpenChatbotModal");
    const chatbotModal = document.getElementById("chatbotModal");
    const chatbotModalClose = document.getElementById("chatbotModalClose");
    const chatbotModalTabs = document.querySelectorAll("[data-cb-tab]");
    const chatbotModalPanes = document.querySelectorAll("[data-cb-pane]");
    const chatbotModalAnalysisBody = document.getElementById("chatbotModalAnalysisBody");

    const apiKeyInput = document.getElementById("chatbotApiKeyInput");
    const btnSaveApiKey = document.getElementById("btnSaveApiKey");
    const btnClearApiKey = document.getElementById("btnClearApiKey");
    const engineStatusBadge = document.getElementById("chatbotEngineStatusBadge");
    const apiKeyFeedback = document.getElementById("chatbotApiKeyFeedback");

    if (!form || !inputText || !messagesViewport) return;

    function switchChatbotModalTab(tabKey) {
      chatbotModalTabs.forEach(t => {
        const active = t.dataset.cbTab === tabKey;
        t.classList.toggle("active", active);
        t.setAttribute("aria-selected", active ? "true" : "false");
      });
      chatbotModalPanes.forEach(p => {
        const active = p.dataset.cbPane === tabKey;
        p.classList.toggle("active", active);
        p.hidden = !active;
        if (active) p.scrollTop = 0;
      });
    }

    function openChatbotModal(tabKey = "labels") {
      if (!chatbotModal) return;
      switchChatbotModalTab(tabKey);
      chatbotModal.classList.add("open");
      syncGlobalModalLock();
    }

    function closeChatbotModal() {
      if (!chatbotModal) return;
      chatbotModal.classList.remove("open");
      syncGlobalModalLock();
    }

    if (btnOpenChatbotModal) {
      btnOpenChatbotModal.addEventListener("click", () => openChatbotModal("labels"));
    }
    if (chatbotModalClose) {
      chatbotModalClose.addEventListener("click", closeChatbotModal);
    }
    if (chatbotModal) {
      bindSafeBackdropClose(chatbotModal, closeChatbotModal);
    }
    chatbotModalTabs.forEach(t => {
      t.addEventListener("click", () => switchChatbotModalTab(t.dataset.cbTab));
    });
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && chatbotModal && chatbotModal.classList.contains("open")) {
        closeChatbotModal();
      }
    });

    const savedKey = localStorage.getItem("mlforkids_api_key") || "";
    if (apiKeyInput) apiKeyInput.value = savedKey;
    updateEngineBadge(savedKey);

    function updateEngineBadge(key, connectedOnline = null) {
      if (!engineStatusBadge) return;
      if (connectedOnline === true) {
        engineStatusBadge.textContent = "Conectado a ML for Kids";
      } else if (key && key.trim().length > 0) {
        engineStatusBadge.textContent = "API Key Configurada";
      } else {
        engineStatusBadge.textContent = "Modo Local Activo";
      }
    }

    if (btnSaveApiKey && apiKeyInput) {
      btnSaveApiKey.addEventListener("click", async () => {
        const rawVal = apiKeyInput.value.trim();
        if (apiKeyFeedback) {
          apiKeyFeedback.removeAttribute("hidden");
          apiKeyFeedback.textContent = "Verificando conexion con Machine Learning for Kids...";
        }
        try {
          const resp = await fetch("/api/chatbot/verify-key", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ api_key: rawVal })
          });
          const json = await resp.json();
          if (json.status === "success" && json.data) {
            const cleanKey = json.data.key || "";
            apiKeyInput.value = cleanKey;
            if (cleanKey) {
              localStorage.setItem("mlforkids_api_key", cleanKey);
            } else {
              localStorage.removeItem("mlforkids_api_key");
            }
            updateEngineBadge(cleanKey, json.data.connected);
            if (apiKeyFeedback) {
              apiKeyFeedback.textContent = json.data.message;
            }
          }
        } catch (err) {
          localStorage.setItem("mlforkids_api_key", rawVal);
          updateEngineBadge(rawVal);
          if (apiKeyFeedback) {
            apiKeyFeedback.textContent = "Llave guardada localmente.";
          }
        }
      });
    }

    if (btnClearApiKey && apiKeyInput) {
      btnClearApiKey.addEventListener("click", () => {
        apiKeyInput.value = "";
        localStorage.removeItem("mlforkids_api_key");
        updateEngineBadge("", false);
        if (apiKeyFeedback) {
          apiKeyFeedback.removeAttribute("hidden");
          apiKeyFeedback.textContent = "Modo Sin Cuenta activo: el modelo entrenado integrado esta listo.";
        }
      });
    }

    const trainLabelSelect = document.getElementById("chatbotTrainLabelSelect");
    const trainTextInput = document.getElementById("chatbotTrainTextInput");
    const btnAddTrainingExample = document.getElementById("btnAddTrainingExample");

    if (btnAddTrainingExample && trainLabelSelect && trainTextInput) {
      btnAddTrainingExample.addEventListener("click", async () => {
        const lbl = trainLabelSelect.value;
        const txt = trainTextInput.value.trim();
        if (!txt) return;
        try {
          const resp = await fetch("/api/chatbot/train", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ label: lbl, text: txt })
          });
          const json = await resp.json();
          if (apiKeyFeedback) {
            apiKeyFeedback.removeAttribute("hidden");
            apiKeyFeedback.textContent = json.message || "Ejemplo entrenado.";
          }
          if (json.status === "success") {
            trainTextInput.value = "";
          }
        } catch (err) {
          if (apiKeyFeedback) {
            apiKeyFeedback.removeAttribute("hidden");
            apiKeyFeedback.textContent = "Error al entrenar el ejemplo.";
          }
        }
      });
    }

    function escapeHtml(str) {
      return String(str)
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;");
    }

    function formatRichText(text) {
      let safe = escapeHtml(text || "");
      safe = safe.replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
      safe = safe.replace(/\*(.+?)\*/g, "<em>$1</em>");
      safe = safe.replace(/`(.+?)`/g, "<code>$1</code>");
      return safe;
    }

    function appendUserMessage(text) {
      const row = document.createElement("div");
      row.className = "chat-msg-row user";
      row.innerHTML = `
        <div class="chat-msg-bubble">
          <span class="chat-user-label">Consulta ingresada</span>
          <p class="chat-user-text">${escapeHtml(text)}</p>
        </div>
      `;
      messagesViewport.appendChild(row);
      requestAnimationFrame(() => {
        const rowTop = row.offsetTop - messagesViewport.offsetTop;
        if (row.offsetHeight > messagesViewport.clientHeight - 24) {
          messagesViewport.scrollTo({
            top: Math.max(0, rowTop - 8),
            behavior: "smooth"
          });
        } else {
          messagesViewport.scrollTo({
            top: messagesViewport.scrollHeight,
            behavior: "smooth"
          });
        }
      });
    }

    function appendBotVerdict(data) {
      const row = document.createElement("div");
      row.className = "chat-msg-row bot";

      const label = data.label || "Desconocido";
      const labelKey = label.toLowerCase();
      const arg = data.argument || {};
      const mainReason = arg.main_reason || data.response || "";
      const multiAnalysis = arg.multi_mention_analysis || null;
      const foundation = arg.foundation || "";

      function populateAnalysisModal() {
        if (!chatbotModalAnalysisBody) return;
        chatbotModalAnalysisBody.innerHTML = `
          <div class="sv-how-card">
            <div class="sv-how-head">
              <strong>Veredicto Principal</strong>
              <span class="chat-verdict-pill etiqueta-${escapeHtml(labelKey)}">${escapeHtml(label)}</span>
            </div>
            <p>${formatRichText(mainReason)}</p>
          </div>
          ${multiAnalysis ? `
          <div class="sv-how-card">
            <div class="sv-how-head"><strong>Desambiguacion de Menciones</strong></div>
            <p>${formatRichText(multiAnalysis)}</p>
          </div>` : ""}
          ${foundation ? `
          <div class="sv-how-card">
            <div class="sv-how-head"><strong>Fundamento Teorico (${escapeHtml(arg.title || label)})</strong></div>
            <p>${formatRichText(foundation)}</p>
          </div>` : ""}
        `;
      }

      populateAnalysisModal();

      const hasExtra = Boolean(multiAnalysis || foundation);
      const modalTriggerHtml = hasExtra
        ? `<button type="button" class="chat-open-modal-btn">Ver desglose por pestañas</button>`
        : "";

      row.innerHTML = `
        <div class="chat-msg-bubble">
          <div class="chat-verdict-header">
            <span class="chat-author-label">Clasificacion</span>
            <span class="chat-verdict-pill etiqueta-${escapeHtml(labelKey)}">${escapeHtml(label)}</span>
          </div>
          <div class="chat-argument-body">
            <p class="chat-argument-paragraph">${formatRichText(mainReason)}</p>
            ${modalTriggerHtml}
          </div>
        </div>
      `;

      const openBtn = row.querySelector(".chat-open-modal-btn");
      if (openBtn) {
        openBtn.addEventListener("click", () => {
          populateAnalysisModal();
          openChatbotModal("analysis");
        });
      }

      messagesViewport.appendChild(row);
      requestAnimationFrame(() => {
        const rowTop = row.offsetTop - messagesViewport.offsetTop;
        if (row.offsetHeight > messagesViewport.clientHeight - 24) {
          messagesViewport.scrollTo({
            top: Math.max(0, rowTop - 8),
            behavior: "smooth"
          });
        } else {
          messagesViewport.scrollTo({
            top: messagesViewport.scrollHeight,
            behavior: "smooth"
          });
        }
      });
    }

    async function submitMessage(rawText) {
      const text = (rawText || "").trim();
      if (!text) return;

      appendUserMessage(text);
      inputText.value = "";

      const apiKey = localStorage.getItem("mlforkids_api_key") || "";
      try {
        const response = await fetch("/api/chatbot/classify", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ text, api_key: apiKey })
        });
        const json = await response.json();
        if (json.status === "success" && json.data) {
          appendBotVerdict(json.data);
        } else {
          appendBotVerdict({
            label: "Desconocido",
            argument: {
              main_reason: "No fue posible procesar la solicitud en este momento."
            }
          });
        }
      } catch (err) {
        appendBotVerdict({
          label: "Desconocido",
          argument: {
            main_reason: "Error de comunicacion con el servidor de clasificacion."
          }
        });
      }
    }

    form.addEventListener("submit", (e) => {
      e.preventDefault();
      submitMessage(inputText.value);
    });

    inputText.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        submitMessage(inputText.value);
      }
    });

    presetChips.forEach(chip => {
      chip.addEventListener("click", () => {
        const promptText = chip.getAttribute("data-prompt");
        if (promptText) {
          submitMessage(promptText);
        }
      });
    });

    if (btnClearChat) {
      btnClearChat.addEventListener("click", () => {
        messagesViewport.innerHTML = `
          <div class="chat-msg-row bot">
            <div class="chat-msg-bubble">
              <div class="chat-verdict-header">
                <span class="chat-author-label">Asistente ML for Kids</span>
                <span class="chat-verdict-pill etiqueta-heuristica">Listo para clasificar</span>
              </div>
              <div class="chat-argument-body">
                <p class="chat-argument-paragraph">
                  Conversacion reiniciada. Escribe cualquier enunciado sobre algoritmos de busqueda o selecciona un ejemplo superior para obtener la etiqueta seleccionada y su argumento.
                </p>
              </div>
            </div>
          </div>
        `;
      });
    }
  }

  /* ==========================================================================
     12. TOASTS GLOBALES, BOTON VOLVER ARRIBA Y ARRANQUE
     ========================================================================== */
  window.showAppToast = function showAppToast(message, tone = "info", durationMs = 3400) {
    const stack = document.getElementById("appToastStack");
    if (!stack || !message) return;

    while (stack.children.length >= 3) {
      stack.firstElementChild.remove();
    }

    const toast = document.createElement("div");
    toast.className = `app-toast${tone === "warn" ? " is-warn" : tone === "error" ? " is-error" : ""}`;
    toast.textContent = String(message);
    stack.appendChild(toast);

    requestAnimationFrame(() => {
      toast.classList.add("is-visible");
    });

    setTimeout(() => {
      toast.classList.remove("is-visible");
      setTimeout(() => toast.remove(), 220);
    }, durationMs);
  };

  function initBackToTop() {
    const btn = document.getElementById("btnBackToTop");
    if (!btn) return;

    const syncVisibility = () => {
      btn.classList.toggle("visible", getPageScrollY() > 420);
    };

    window.addEventListener("scroll", syncVisibility, { passive: true });
    document.addEventListener("scroll", syncVisibility, { passive: true, capture: true });
    syncVisibility();

    btn.addEventListener("click", () => {
      scrollPageToY(0, true);
    });
  }

  function initResponsiveLayout() {
    const topNav = document.getElementById("topNavBar");
    if (!topNav) return;

    const updateNavHeight = () => {
      const h = topNav.offsetHeight;
      if (h > 0) {
        document.documentElement.style.setProperty("--nav-height", `${h}px`);
      }
    };

    updateNavHeight();
    window.addEventListener("resize", updateNavHeight);
    if (typeof ResizeObserver !== "undefined") {
      const ro = new ResizeObserver(updateNavHeight);
      ro.observe(topNav);
    }
  }

  initTheme();
  initResponsiveLayout();
  initBackToTop();
  initNavigation();
  initLightbox();
  initMachineLearningSimulator();
  initEssayToc();
  initMLForKidsChatbot();
  loadConcepts();
});
