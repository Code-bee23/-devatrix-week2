const chatForm = document.getElementById("chat-form");
const questionInput = document.getElementById("question-input");
const sendBtn = document.getElementById("send-btn");
const messagesList = document.getElementById("messages-list");
const emptyState = document.getElementById("empty-state");
const chatContainer = document.getElementById("chat-container");
const errorBanner = document.getElementById("error-banner");
const newChatBtn = document.getElementById("new-chat-btn");
const clearChatBtn = document.getElementById("clear-chat-btn");
const statusBadge = document.getElementById("status-badge");
const statusText = document.getElementById("status-text");
const sourcesList = document.getElementById("sources-list");
const sidebar = document.getElementById("sidebar");
const sidebarBackdrop = document.getElementById("sidebar-backdrop");
const menuToggleBtn = document.getElementById("menu-toggle-btn");

let isProcessing = false;

function showError(message) {
  errorBanner.textContent = message;
  errorBanner.classList.remove("hidden");
}

function clearError() {
  errorBanner.textContent = "";
  errorBanner.classList.add("hidden");
}

function setProcessingState(loading) {
  isProcessing = loading;
  sendBtn.disabled = loading;
  questionInput.disabled = loading;
  sendBtn.textContent = loading ? "Sending..." : "Send";
}

function scrollToBottom() {
  chatContainer.scrollTop = chatContainer.scrollHeight;
}

function resetConversation() {
  messagesList.innerHTML = "";
  emptyState.classList.remove("hidden");
  clearError();
  questionInput.value = "";
  questionInput.style.height = "auto";
  questionInput.focus();
}

function appendUserMessage(text) {
  emptyState.classList.add("hidden");
  const row = document.createElement("div");
  row.className = "message-row user";

  const bubble = document.createElement("div");
  bubble.className = "bubble";
  bubble.textContent = text;

  row.appendChild(bubble);
  messagesList.appendChild(row);
  scrollToBottom();
}

function appendTypingIndicator() {
  const row = document.createElement("div");
  row.className = "message-row assistant";
  row.id = "typing-indicator-row";

  const bubble = document.createElement("div");
  bubble.className = "bubble";
  bubble.innerHTML = `
    <div class="typing-dots" aria-label="Assistant is thinking">
      <span></span><span></span><span></span>
    </div>
  `;

  row.appendChild(bubble);
  messagesList.appendChild(row);
  scrollToBottom();
}

function removeTypingIndicator() {
  const el = document.getElementById("typing-indicator-row");
  if (el) {
    el.remove();
  }
}

function appendAssistantMessage(data) {
  const row = document.createElement("div");
  row.className = "message-row assistant";

  const bubble = document.createElement("div");
  bubble.className = "bubble";

  const tag = document.createElement("span");
  tag.className = `support-tag ${data.supported ? "supported" : "unsupported"}`;
  tag.textContent = data.supported
    ? "Supported by Official MIT Sources"
    : "Insufficient Evidence / Clarification Needed";

  const answerText = document.createElement("div");
  answerText.textContent = data.answer || "No response received.";

  bubble.appendChild(tag);
  bubble.appendChild(answerText);

  if (Array.isArray(data.citations) && data.citations.length > 0) {
    const citationsBox = document.createElement("div");
    citationsBox.className = "citations-box";

    const citationsTitle = document.createElement("div");
    citationsTitle.className = "citations-title";
    citationsTitle.textContent = "Verified Source Citations";
    citationsBox.appendChild(citationsTitle);

    const grid = document.createElement("div");
    grid.className = "citations-grid";

    data.citations.forEach((cite) => {
      const card = document.createElement("div");
      card.className = "citation-card";

      const meta = document.createElement("div");
      meta.className = "citation-meta";

      const idSpan = document.createElement("span");
      idSpan.className = "citation-id";
      idSpan.textContent = cite.source_id;
      meta.appendChild(idSpan);

      if (typeof cite.similarity_score === "number") {
        const scoreSpan = document.createElement("span");
        scoreSpan.className = "citation-score";
        scoreSpan.textContent = `Score: ${cite.similarity_score.toFixed(3)}`;
        meta.appendChild(scoreSpan);
      }

      const link = document.createElement("a");
      link.className = "citation-link";
      link.href = cite.source_url;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      link.textContent = cite.title || cite.source_id;

      const section = document.createElement("div");
      section.className = "citation-section";
      section.textContent = `${cite.section} (${cite.chunk_id})`;

      card.appendChild(meta);
      card.appendChild(link);
      card.appendChild(section);
      grid.appendChild(card);
    });

    citationsBox.appendChild(grid);
    bubble.appendChild(citationsBox);
  }

  row.appendChild(bubble);
  messagesList.appendChild(row);
  scrollToBottom();
}

async function submitQuestion(rawQuestion) {
  const question = rawQuestion.trim();
  if (!question || isProcessing) {
    return;
  }

  clearError();
  appendUserMessage(question);
  questionInput.value = "";
  questionInput.style.height = "auto";
  setProcessingState(true);
  appendTypingIndicator();

  try {
    const response = await fetch("/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    });

    const payload = await response.json();
    removeTypingIndicator();

    if (!response.ok) {
      const detail = payload.detail || "Failed to get a response from the server.";
      showError(detail);
      return;
    }

    if (payload.error && payload.status === "llm_error") {
      showError(payload.error);
    }

    appendAssistantMessage(payload);
  } catch (err) {
    removeTypingIndicator();
    showError("Network error: Unable to reach the FastAPI backend.");
  } finally {
    setProcessingState(false);
    questionInput.focus();
  }
}

async function loadHealthAndMeta() {
  try {
    const healthRes = await fetch("/health");
    if (!healthRes.ok) {
      throw new Error("Health check failed");
    }
    const health = await healthRes.json();
    statusBadge.className = "status-badge status-online";
    statusText.textContent = health.groq_configured ? "Online (Groq Ready)" : "Online (No API Key)";
  } catch {
    statusBadge.className = "status-badge status-offline";
    statusText.textContent = "Backend Offline";
  }

  try {
    const statsRes = await fetch("/stats");
    if (statsRes.ok) {
      const stats = await statsRes.json();
      document.getElementById("stat-docs").textContent = stats.document_count;
      document.getElementById("stat-chunks").textContent = stats.chunk_count;
      document.getElementById("stat-topk").textContent = stats.top_k;
      document.getElementById("stat-thresh").textContent = stats.similarity_threshold;
    }
  } catch {
    // Keep placeholders
  }

  try {
    const sourcesRes = await fetch("/sources");
    if (sourcesRes.ok) {
      const data = await sourcesRes.json();
      sourcesList.innerHTML = "";
      (data.sources || []).forEach((src) => {
        const li = document.createElement("li");
        li.className = "source-item";

        const badge = document.createElement("span");
        badge.className = "source-item-id";
        badge.textContent = src.source_id;

        const link = document.createElement("a");
        link.className = "source-item-title";
        link.href = src.url;
        link.target = "_blank";
        link.rel = "noopener noreferrer";
        link.textContent = src.title;

        const sec = document.createElement("div");
        sec.className = "source-item-section";
        sec.textContent = src.section;

        li.appendChild(badge);
        li.appendChild(link);
        li.appendChild(sec);
        sourcesList.appendChild(li);
      });
    }
  } catch {
    sourcesList.innerHTML = '<li class="source-item">Failed to load sources.</li>';
  }
}

chatForm.addEventListener("submit", (event) => {
  event.preventDefault();
  submitQuestion(questionInput.value);
});

questionInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    submitQuestion(questionInput.value);
  }
});

questionInput.addEventListener("input", () => {
  questionInput.style.height = "auto";
  questionInput.style.height = `${Math.min(questionInput.scrollHeight, 140)}px`;
});

document.querySelectorAll(".suggestion-chip").forEach((btn) => {
  btn.addEventListener("click", () => {
    const q = btn.getAttribute("data-question") || "";
    submitQuestion(q);
  });
});

newChatBtn.addEventListener("click", () => {
  resetConversation();
  sidebar.classList.remove("open");
  sidebarBackdrop.classList.remove("open");
});

clearChatBtn.addEventListener("click", resetConversation);

menuToggleBtn.addEventListener("click", () => {
  sidebar.classList.toggle("open");
  sidebarBackdrop.classList.toggle("open");
});

sidebarBackdrop.addEventListener("click", () => {
  sidebar.classList.remove("open");
  sidebarBackdrop.classList.remove("open");
});

loadHealthAndMeta();
