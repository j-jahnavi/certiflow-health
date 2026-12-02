(() => {
  const SAMPLES = {
    soap: {
      docType: "SOAP_NOTE",
      text: "HPI: 64yo male with acute chest pain and shortness of breath. Denies fever or chills. Rule out pulmonary embolism given dyspnea and D-dimer 1250 ng/mL. BP 148/92 mmHg, HR 96 bpm, SpO2 95%. PMH: History of hypertension, currently taking lisinopril 10 mg daily.",
    },
    discharge: {
      docType: "DISCHARGE_SUMMARY",
      text: "Hospital Course: Admitted for hyperkalemia (potassium 5.9 mEq/L). Discontinued lisinopril 20 mg PO daily on admission. Hold hydrochlorothiazide; also d/c trazodone 50 mg qhs. Discharged on amlodipine 5 mg PO daily and rosuvastatin 10 mg daily. Follow up with cardiology in 2 weeks.",
    },
    lasa: {
      docType: "SOAP_NOTE",
      text: "Assessment: Continue Celexa 200 mg daily for mood. Patient also reports mild dizziness, denies chest pain.",
    },
  };

  let lastResult = null;
  let selectedEntityId = null;
  const AUTH_STORAGE_KEY = "certiflow_api_key";

  const $ = (id) => document.getElementById(id);

  function getAuthHeaders(extra = {}) {
    const key = sessionStorage.getItem(AUTH_STORAGE_KEY) || "";
    return key ? { ...extra, "X-API-Key": key } : extra;
  }

  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function showError(msg) {
    const banner = $("error-banner");
    if (!msg) {
      banner.classList.add("hidden");
      banner.textContent = "";
      return;
    }
    banner.textContent = msg;
    banner.classList.remove("hidden");
  }

  async function checkHealth() {
    const pill = $("health-pill");
    try {
      const resp = await fetch("/health");
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const data = await resp.json();
      pill.textContent = `API Online (${data.environment})`;
      pill.className = "pill pill-success";
      if (data.auth_required) {
        $("auth-card").classList.remove("hidden");
        const saved = sessionStorage.getItem(AUTH_STORAGE_KEY);
        if (saved) $("api-key-input").value = saved;
      }
    } catch (err) {
      pill.textContent = "API Offline";
      pill.className = "pill pill-danger";
    }
  }

  $("save-api-key-btn").addEventListener("click", () => {
    const val = $("api-key-input").value.trim();
    if (val) {
      sessionStorage.setItem(AUTH_STORAGE_KEY, val);
      showError("");
      $("save-api-key-btn").textContent = "Saved";
      setTimeout(() => ($("save-api-key-btn").textContent = "Unlock"), 1200);
    }
  });

  // Input mode tabs
  document.querySelectorAll("[data-input-tab]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.inputTab;
      document.querySelectorAll("[data-input-tab]").forEach((b) => {
        b.classList.toggle("active", b === btn);
        b.setAttribute("aria-selected", String(b === btn));
      });
      $("text-pane").classList.toggle("hidden", target !== "text");
      $("audio-pane").classList.toggle("hidden", target !== "audio");
      showError("");
    });
  });

  // Output view tabs
  document.querySelectorAll("[data-output-tab]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.outputTab;
      document.querySelectorAll("[data-output-tab]").forEach((b) => {
        b.classList.toggle("active", b === btn);
      });
      ["review", "fhir", "safety", "audit"].forEach((name) => {
        $(`tab-${name}`).classList.toggle("hidden", name !== target);
      });
      if (target === "audit") {
        loadMetricsAndAudit();
      }
    });
  });

  // Toggle discharge fields
  function syncDischargeFields() {
    const isDischarge = $("doc-type").value === "DISCHARGE_SUMMARY";
    $("discharge-fields").classList.toggle("hidden", !isDischarge);
  }
  $("doc-type").addEventListener("change", syncDischargeFields);
  syncDischargeFields();

  // Sample buttons
  document.querySelectorAll("[data-sample]").forEach((btn) => {
    btn.addEventListener("click", () => {
      const sample = SAMPLES[btn.dataset.sample];
      if (!sample) return;
      $("doc-type").value = sample.docType;
      syncDischargeFields();
      $("raw-text").value = sample.text;
      showError("");
    });
  });

  // Audio upload / drag-and-drop
  const dropzone = $("dropzone");
  const audioInput = $("audio-file");
  const audioBtn = $("certify-audio-btn");
  const fileLabel = $("selected-file-name");

  function updateSelectedAudio(file) {
    if (!file) {
      audioBtn.disabled = true;
      fileLabel.classList.add("hidden");
      return;
    }
    fileLabel.textContent = `Selected: ${file.name} (${(file.size / 1024).toFixed(1)} KB)`;
    fileLabel.classList.remove("hidden");
    audioBtn.disabled = false;
  }

  $("browse-audio-btn").addEventListener("click", () => audioInput.click());
  audioInput.addEventListener("change", () => updateSelectedAudio(audioInput.files[0]));

  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  });
  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
    if (e.dataTransfer.files.length) {
      audioInput.files = e.dataTransfer.files;
      updateSelectedAudio(e.dataTransfer.files[0]);
    }
  });

  function buildEncounterMeta() {
    if ($("doc-type").value !== "DISCHARGE_SUMMARY") return null;
    const [code, display] = $("disposition-select").value.split("|");
    const meta = {
      discharge_disposition_code: code,
      discharge_disposition_display: display,
    };
    const admit = $("admit-dt").value;
    const disch = $("discharge-dt").value;
    if (admit) meta.admission_datetime = new Date(admit).toISOString();
    if (disch) meta.discharge_datetime = new Date(disch).toISOString();
    return meta;
  }

  // Certify text
  $("certify-text-btn").addEventListener("click", async () => {
    showError("");
    const rawText = $("raw-text").value;
    if (!rawText.trim()) {
      showError("Please enter or load a clinical note before certifying.");
      return;
    }

    const btn = $("certify-text-btn");
    btn.disabled = true;
    $("submit-status").textContent = "Running 5-stage certification pipeline…";

    try {
      const payload = {
        raw_text: rawText,
        document_type: $("doc-type").value,
        actor: $("actor-input").value.trim() || "clinician-web-ui",
      };
      const meta = buildEncounterMeta();
      if (meta) payload.encounter_meta = meta;

      const resp = await fetch("/api/v1/certify/text", {
        method: "POST",
        headers: getAuthHeaders({ "Content-Type": "application/json" }),
        body: JSON.stringify(payload),
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || `HTTP ${resp.status}`);
      renderResult(data);
      $("submit-status").textContent = `Completed in ${data.latency_ms} ms`;
    } catch (err) {
      showError(`Certification failed: ${err.message}`);
      $("submit-status").textContent = "";
    } finally {
      btn.disabled = false;
    }
  });

  // Certify audio
  audioBtn.addEventListener("click", async () => {
    showError("");
    const file = audioInput.files[0];
    if (!file) return;

    audioBtn.disabled = true;
    $("audio-status").textContent = "Transcribing & certifying audio…";

    try {
      const form = new FormData();
      form.append("file", file);
      form.append("document_type", $("doc-type").value);
      form.append("actor", $("actor-input").value.trim() || "clinician-web-ui");

      const resp = await fetch("/api/v1/certify/audio", {
        method: "POST",
        headers: getAuthHeaders(),
        body: form,
      });
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.detail || `HTTP ${resp.status}`);
      renderResult(data);
      $("audio-status").textContent = `Completed in ${data.latency_ms} ms`;
    } catch (err) {
      showError(`Audio certification failed: ${err.message}`);
      $("audio-status").textContent = "";
    } finally {
      audioBtn.disabled = false;
    }
  });

  function findResourceById(bundle, resourceId) {
    if (!bundle || !Array.isArray(bundle.entry)) return null;
    const hit = bundle.entry.find((e) => e.resource && e.resource.id === resourceId);
    return hit ? hit.resource : null;
  }

  function renderHighlightedSource(sourceText, links) {
    const container = $("highlighted-source");
    if (!links.length) {
      container.textContent = sourceText;
      return;
    }

    const sorted = [...links].sort((a, b) => a.char_start - b.char_start || a.char_end - b.char_end);
    let cursor = 0;
    let html = "";

    for (const link of sorted) {
      if (link.char_start < cursor || link.char_end > sourceText.length) continue;
      if (link.char_start > cursor) {
        html += escapeHtml(sourceText.slice(cursor, link.char_start));
      }
      const spanText = escapeHtml(sourceText.slice(link.char_start, link.char_end));
      const isSelected = link.entity_id === selectedEntityId ? " selected" : "";
      html += `<span class="hl-span hl-${link.assertion}${isSelected}" data-entity-id="${escapeHtml(link.entity_id)}" title="${escapeHtml(link.resource_type)} · ${escapeHtml(link.assertion)}">${spanText}</span>`;
      cursor = link.char_end;
    }
    if (cursor < sourceText.length) {
      html += escapeHtml(sourceText.slice(cursor));
    }
    container.innerHTML = html;

    container.querySelectorAll("[data-entity-id]").forEach((el) => {
      el.addEventListener("click", () => selectEntity(el.dataset.entityId));
    });
  }

  function selectEntity(entityId) {
    selectedEntityId = entityId;
    if (!lastResult) return;

    document.querySelectorAll(".hl-span").forEach((el) => {
      el.classList.toggle("selected", el.dataset.entityId === entityId);
    });
    document.querySelectorAll("#provenance-tbody tr").forEach((tr) => {
      tr.classList.toggle("selected", tr.dataset.entityId === entityId);
    });

    const link = lastResult.clinician_review.provenance_links.find((l) => l.entity_id === entityId);
    const inspector = $("span-inspector");
    if (!link) {
      inspector.classList.add("hidden");
      return;
    }

    const res = findResourceById(lastResult.fhir_bundle, link.resource_id);
    const resStatus = res && res.status ? res.status : res && res.verificationStatus ? res.verificationStatus.coding[0].code : "-";
    const audioWindow =
      link.audio_timestamp_start != null && link.audio_timestamp_end != null
        ? `${link.audio_timestamp_start.toFixed(2)}s – ${link.audio_timestamp_end.toFixed(2)}s`
        : "N/A (text input)";

    $("inspector-body").innerHTML = `
      <div><strong>Verbatim Span:</strong><br/><code>${escapeHtml(link.verbatim_text)}</code></div>
      <div><strong>FHIR Resource:</strong><br/>${escapeHtml(link.resource_type)}/${escapeHtml(link.resource_id)} (${escapeHtml(resStatus)})</div>
      <div><strong>Terminology:</strong><br/>${escapeHtml(link.terminology_display || "-")} (<code>${escapeHtml(link.terminology_code || "-")}</code>)</div>
      <div><strong>Assertion / Temporality:</strong><br/>${escapeHtml(link.assertion)} / ${escapeHtml(link.temporality)}</div>
      <div><strong>Source Offsets:</strong><br/><code>[${link.char_start}, ${link.char_end})</code></div>
      <div><strong>Audio Timestamps:</strong><br/>${escapeHtml(audioWindow)}</div>
      <div><strong>Provenance ID:</strong><br/><code>${escapeHtml(link.provenance_id)}</code></div>
      <div><strong>Confidence:</strong><br/>${(link.confidence_score * 100).toFixed(1)}%</div>
    `;
    inspector.classList.remove("hidden");
  }

  function renderResult(data) {
    lastResult = data;
    selectedEntityId = null;
    $("span-inspector").classList.add("hidden");
    $("results-section").classList.remove("hidden");

    const rev = data.clinician_review;
    const isCertified = data.status === "CERTIFIED";
    const badge = $("cert-status-badge");
    badge.textContent = data.status.replace(/_/g, " ");
    badge.className = `badge ${isCertified ? "badge-certified" : "badge-review"}`;

    $("summary-meta").textContent = `doc=${data.document_id} | type=${rev.document_type} | sha256=${rev.source_sha256.slice(0, 16)}…`;

    $("kpi-resources").textContent = String(rev.provenance_links.length);
    $("kpi-stopped").textContent = String(rev.stopped_medications.length);
    $("kpi-lasa").textContent = String(rev.lasa_alerts.length);
    $("kpi-unmapped").textContent = String(rev.unmapped_entities.length);
    $("kpi-valid").textContent = rev.validation_report.valid ? "PASS" : "FAIL";
    $("kpi-valid").style.color = rev.validation_report.valid ? "var(--success)" : "var(--danger)";
    $("kpi-latency").textContent = `${data.latency_ms} ms`;

    // LASA alerts
    const lasaPanel = $("lasa-panel");
    if (rev.lasa_alerts.length) {
      $("lasa-list").innerHTML = rev.lasa_alerts
        .map(
          (a) =>
            `<li><strong>${escapeHtml(a.drug_a)}</strong> vs <strong>${escapeHtml(a.drug_b)}</strong> (${escapeHtml(a.severity)}): ${escapeHtml(a.reason)}</li>`
        )
        .join("");
      lasaPanel.classList.remove("hidden");
    } else {
      lasaPanel.classList.add("hidden");
    }

    // Stopped meds
    const stoppedPanel = $("stopped-panel");
    if (rev.stopped_medications.length) {
      $("stopped-list").innerHTML = rev.stopped_medications
        .map((m) => {
          const res = findResourceById(data.fhir_bundle, m.resource_id);
          const status = res ? res.status : "stopped";
          return `<li><code>${escapeHtml(m.verbatim_text)}</code> &rarr; <strong>MedicationRequest.status = "${escapeHtml(status)}"</strong> (${escapeHtml(m.terminology_display || "")} · RxNorm ${escapeHtml(m.terminology_code || "-")})</li>`;
        })
        .join("");
      stoppedPanel.classList.remove("hidden");
    } else {
      stoppedPanel.classList.add("hidden");
    }

    // Highlighted source + table
    renderHighlightedSource(rev.source_text, rev.provenance_links);
    $("entity-count-label").textContent = `${rev.provenance_links.length} resources`;

    $("provenance-tbody").innerHTML = rev.provenance_links
      .map((link) => {
        const res = findResourceById(data.fhir_bundle, link.resource_id);
        let fhirBadge = link.assertion;
        if (res && res.resourceType === "MedicationRequest") {
          fhirBadge = `${link.assertion} · status=${res.status}`;
        } else if (res && res.resourceType === "Condition" && res.verificationStatus) {
          fhirBadge = `${link.assertion} · ${res.verificationStatus.coding[0].code}`;
        }
        return `
          <tr data-entity-id="${escapeHtml(link.entity_id)}">
            <td><code>${escapeHtml(link.verbatim_text)}</code></td>
            <td>${escapeHtml(link.resource_type)}</td>
            <td><strong>${escapeHtml(link.terminology_code || "-")}</strong><br/><span class="helper-text">${escapeHtml(link.terminology_display || "")}</span></td>
            <td>${escapeHtml(fhirBadge)}</td>
            <td><code>[${link.char_start}, ${link.char_end})</code></td>
          </tr>
        `;
      })
      .join("");

    document.querySelectorAll("#provenance-tbody tr").forEach((tr) => {
      tr.addEventListener("click", () => selectEntity(tr.dataset.entityId));
    });

    // FHIR Bundle JSON
    $("fhir-bundle-meta").textContent = `${data.fhir_bundle.entry ? data.fhir_bundle.entry.length : 0} bundle entries`;
    $("fhir-json-pre").textContent = JSON.stringify(data.fhir_bundle, null, 2);

    // Validation & Safety tab
    $("val-source-pill").textContent = rev.validation_report.validator_source;
    const issuesHtml = rev.validation_report.issues.length
      ? `<ul class="mini-list">${rev.validation_report.issues
          .map((i) => `<li><strong>[${escapeHtml(i.severity)}]</strong> <code>${escapeHtml(i.location)}</code> (${escapeHtml(i.code)}): ${escapeHtml(i.diagnostics)}</li>`)
          .join("")}</ul>`
      : `<p class="helper-text">Zero structural or US Core errors reported.</p>`;

    $("validation-details").innerHTML = `
      <p><strong>Valid:</strong> ${rev.validation_report.valid ? "Yes" : "No"} | <strong>Repair Attempted:</strong> ${rev.validation_report.repair_attempted} | <strong>Repair Succeeded:</strong> ${rev.validation_report.repair_succeeded}</p>
      ${issuesHtml}
    `;

    const unmappedHtml = rev.unmapped_entities.length
      ? `<h4>Unmapped Entities (${rev.unmapped_entities.length})</h4><ul class="mini-list">${rev.unmapped_entities
          .map((u) => `<li><code>${escapeHtml(u.entity.verbatim_text)}</code> (${escapeHtml(u.entity.category)}) — confidence ${(u.grounding_confidence * 100).toFixed(1)}%</li>`)
          .join("")}</ul>`
      : `<p class="helper-text">No unmapped entities.</p>`;

    const catchesHtml = rev.hallucination_catches.length
      ? `<h4>Safety / Hallucination Catches (${rev.hallucination_catches.length})</h4><ul class="mini-list">${rev.hallucination_catches
          .map((h) => `<li><strong>${escapeHtml(h.category)}</strong> (${escapeHtml(h.stage)}): ${escapeHtml(h.detail)}</li>`)
          .join("")}</ul>`
      : `<p class="helper-text">No hallucination or safety catches triggered.</p>`;

    $("safety-events-details").innerHTML = unmappedHtml + catchesHtml;

    loadMetricsAndAudit();
  }

  async function loadMetricsAndAudit() {
    try {
      const [metricsResp, auditResp] = await Promise.all([
        fetch("/api/v1/metrics", { headers: getAuthHeaders() }),
        fetch("/api/v1/audit", { headers: getAuthHeaders() }),
      ]);
      const metrics = await metricsResp.json();
      const audit = await auditResp.json();

      const counters = Object.entries(metrics.counters || {})
        .map(([k, v]) => `<li><code>${escapeHtml(k)}</code>: <strong>${escapeHtml(v)}</strong></li>`)
        .join("");

      $("telemetry-details").innerHTML = `
        <p><strong>Average Latency:</strong> ${escapeHtml(metrics.avg_latency_ms)} ms</p>
        <ul class="mini-list">${counters || "<li>No events recorded yet.</li>"}</ul>
      `;

      const chainPill = $("audit-chain-pill");
      chainPill.textContent = audit.chain_valid ? `Chain Valid (${audit.count})` : "Chain Invalid";
      chainPill.className = `pill ${audit.chain_valid ? "pill-success" : "pill-danger"}`;

      const recent = (audit.records || []).slice(-8).reverse();
      $("audit-details").innerHTML = recent.length
        ? `<ul class="mini-list">${recent
            .map(
              (r) =>
                `<li>#${r.sequence} <strong>${escapeHtml(r.action)}</strong> by <code>${escapeHtml(r.actor)}</code> on <code>${escapeHtml(r.document_id)}</code> (hash <code>${escapeHtml(r.entry_hash.slice(0, 12))}…</code>)</li>`
            )
            .join("")}</ul>`
        : `<p class="helper-text">No audit records yet.</p>`;
    } catch (err) {
      $("telemetry-details").textContent = `Unable to load metrics: ${err.message}`;
    }
  }

  $("refresh-audit-btn").addEventListener("click", loadMetricsAndAudit);

  $("copy-fhir-btn").addEventListener("click", async () => {
    if (!lastResult) return;
    await navigator.clipboard.writeText(JSON.stringify(lastResult.fhir_bundle, null, 2));
    $("copy-fhir-btn").textContent = "Copied!";
    setTimeout(() => ($("copy-fhir-btn").textContent = "Copy FHIR JSON"), 1400);
  });

  $("download-fhir-btn").addEventListener("click", () => {
    if (!lastResult) return;
    const blob = new Blob([JSON.stringify(lastResult.fhir_bundle, null, 2)], {
      type: "application/fhir+json",
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${lastResult.document_id}-fhir-r4-bundle.json`;
    a.click();
    URL.revokeObjectURL(url);
  });

  checkHealth();
})();
