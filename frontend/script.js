const chatForm = document.getElementById("chatForm");
const messageInput = document.getElementById("messageInput");
const chatWindow = document.getElementById("chatWindow");
const toggleBtn = document.getElementById("toggleBtn");
const chatShell = document.getElementById("chatShell");
const conversationHistory = [];
const MAX_HISTORY_MESSAGES = 12;

function appendMessage(role, text) {
  const div = document.createElement("div");
  div.className = `msg ${role}`;
  div.textContent = text;
  chatWindow.appendChild(div);
  chatWindow.scrollTop = chatWindow.scrollHeight;
  return div;
}

function appendBotResponse(text, links, timestamp, videoLink) {
  const div = document.createElement("div");
  div.className = "msg bot";

  const lines = text.split("\n").filter((line) => line.trim());
  const serviceItems = lines.filter((line) => /^[\-\*\u2022]|\d+\./.test(line.trim()));

  if (serviceItems.length > 3) {
    const textBeforeItems = lines.slice(0, lines.indexOf(serviceItems[0])).join("\n");
    if (textBeforeItems.trim()) {
      const intro = document.createElement("div");
      intro.textContent = textBeforeItems;
      div.appendChild(intro);
    }

    const grid = document.createElement("div");
    grid.className = "services-grid";
    serviceItems.forEach((item) => {
      const service = document.createElement("div");
      service.className = "service-item";
      service.textContent = item.replace(/^[\-\*\u2022]|\d+\./, "").trim();
      grid.appendChild(service);
    });
    div.appendChild(grid);
  } else {
    const answer = document.createElement("div");
    answer.textContent = text;
    div.appendChild(answer);
  }

  const uniqueLinks = Array.from(
    new Set(
      (Array.isArray(links) ? links : []).filter((u) => /^https?:\/\//i.test(String(u || "").trim()))
    )
  );

  if (uniqueLinks.length > 0) {
    const intro = document.createElement("div");
    intro.className = "link-intro";
    intro.textContent = "Reference";
    div.appendChild(intro);

    const list = document.createElement("div");
    for (const url of uniqueLinks) {
      const line = document.createElement("div");
      line.className = "link-item";
      const a = document.createElement("a");
      a.href = url;
      a.target = "_blank";
      a.rel = "noopener noreferrer";
      a.textContent = url;
      line.appendChild(a);
      list.appendChild(line);
    }
    div.appendChild(list);
  }

  if (timestamp || videoLink) {
    const citation = document.createElement("div");
    citation.className = "link-intro";
    citation.textContent = `Timestamp: ${timestamp || "N/A"}`;
    div.appendChild(citation);

    if (videoLink) {
      const line = document.createElement("div");
      line.className = "link-item";
      const a = document.createElement("a");
      a.href = videoLink;
      a.target = "_blank";
      a.rel = "noopener noreferrer";
      a.textContent = "Open video at timestamp";
      line.appendChild(a);
      div.appendChild(line);
    }
  }

  chatWindow.appendChild(div);
  chatWindow.scrollTop = chatWindow.scrollHeight;
  return div;
}

function pushHistory(role, content) {
  conversationHistory.push({ role, content });
  if (conversationHistory.length > MAX_HISTORY_MESSAGES) {
    conversationHistory.splice(0, conversationHistory.length - MAX_HISTORY_MESSAGES);
  }
}

async function sendMessage(question, thinkingMsgEl = null) {
  try {
    const res = await fetch("/chat", {
      method: "POST",
      headers: {
        "Content-Type": "application/json"
      },
      body: JSON.stringify({ question, history: conversationHistory })
    });

    const data = await res.json();

    if (!res.ok) {
      throw new Error(data.error || "Request failed");
    }

    const answerText = data.answer || "No response.";
    if (thinkingMsgEl && thinkingMsgEl.parentNode) {
      thinkingMsgEl.remove();
    }
    appendBotResponse(
      answerText,
      data.related_urls || data.url,
      data.timestamp || "",
      data.video_link || ""
    );
    pushHistory("user", question);
    pushHistory("assistant", answerText);
  } catch (err) {
    if (thinkingMsgEl && thinkingMsgEl.parentNode) {
      thinkingMsgEl.remove();
    }
    const errorText = "Error: " + err.message;
    appendMessage("bot", errorText);
    pushHistory("user", question);
    pushHistory("assistant", errorText);
  }
}

chatForm.addEventListener("submit", async (e) => {
  e.preventDefault();

  const question = messageInput.value.trim();
  if (!question) return;

  appendMessage("user", question);
  messageInput.value = "";

  const thinkingMsgEl = appendMessage("bot", "Analyzing transcript...");
  await sendMessage(question, thinkingMsgEl);
});

toggleBtn.addEventListener("click", () => {
  const isHidden = chatShell.classList.toggle("hidden");
  toggleBtn.textContent = isHidden ? "Show Chat" : "Hide Chat";
});

appendMessage("bot", "Ask your question. I will answer from transcript evidence with timestamp.");
