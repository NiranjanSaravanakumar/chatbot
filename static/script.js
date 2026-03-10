/**
 * PDF Study Assistant – Frontend Script
 * =======================================
 * Handles dynamic rendering of chat messages, auto-scrolling,
 * and timestamp formatting inside the custom HTML component.
 *
 * This script is injected inline into templates/index.html by app.py.
 * Chat data arrives as a JSON array from Streamlit session state.
 */

// ────────────────────────────────────────────────────────────
// Type definitions (TypeScript-style JSDoc for better tooling)
// ────────────────────────────────────────────────────────────

/**
 * @typedef {Object} ChatMessage
 * @property {"user"|"assistant"} role  – Who sent the message.
 * @property {string}             content – The message text.
 */

// ────────────────────────────────────────────────────────────
// DOM references
// ────────────────────────────────────────────────────────────

/** @type {HTMLElement} */
var chatMessagesEl = document.getElementById("chatMessages");
/** @type {HTMLElement} */
var welcomeMsgEl   = document.getElementById("welcomeMsg");
/** @type {HTMLElement} */
var pdfLabelEl     = document.getElementById("pdf-label");
/** @type {HTMLElement} */
var spinnerEl      = document.getElementById("loadingSpinner");

// ────────────────────────────────────────────────────────────
// Utility helpers
// ────────────────────────────────────────────────────────────

/**
 * Create an HTML element with optional classes and text content.
 * @param {string}   tag       – Tag name (e.g. "div").
 * @param {string[]} classes   – CSS class names.
 * @param {string}   [text]    – Optional inner text.
 * @returns {HTMLElement}
 */
function createElement(tag, classes, text) {
  var el = document.createElement(tag);
  if (classes && classes.length) {
    classes.forEach(function (c) { el.classList.add(c); });
  }
  if (text) { el.textContent = text; }
  return el;
}

/**
 * Return a short human-readable timestamp (HH:MM).
 * @returns {string}
 */
function currentTime() {
  var now = new Date();
  return (
    String(now.getHours()).padStart(2, "0") +
    ":" +
    String(now.getMinutes()).padStart(2, "0")
  );
}

/**
 * Scroll the chat messages container to the bottom smoothly.
 */
function scrollToBottom() {
  if (chatMessagesEl) {
    chatMessagesEl.scrollTop = chatMessagesEl.scrollHeight;
  }
}

// ────────────────────────────────────────────────────────────
// Message rendering
// ────────────────────────────────────────────────────────────

/**
 * Build a single message row element (avatar + bubble + timestamp).
 * @param {ChatMessage} msg – The chat message object.
 * @returns {HTMLElement}
 */
function buildMessageRow(msg) {
  var isUser = msg.role === "user";

  // Row wrapper
  var row = createElement("div", ["message-row", msg.role]);

  // Avatar
  var avatarClasses = isUser
    ? ["avatar", "user-avatar"]
    : ["avatar", "bot-avatar"];
  var avatarText = isUser ? "🧑" : "🤖";
  var avatar = createElement("div", avatarClasses, avatarText);

  // Bubble
  var bubbleClasses = isUser
    ? ["bubble", "user-bubble"]
    : ["bubble", "bot-bubble"];
  var bubble = createElement("div", bubbleClasses, msg.content);

  // Timestamp
  var ts = createElement("div", ["timestamp"], currentTime());

  // Assemble
  var contentWrap = createElement("div", []);
  contentWrap.appendChild(bubble);
  contentWrap.appendChild(ts);

  if (isUser) {
    row.appendChild(contentWrap);
    row.appendChild(avatar);
  } else {
    row.appendChild(avatar);
    row.appendChild(contentWrap);
  }

  return row;
}

/**
 * Render an entire chat history array into the messages container.
 * Called once when the component initialises.
 *
 * @param {ChatMessage[]} messages – Array of chat messages.
 * @param {string}        pdfName – Name of the uploaded PDF (for display).
 */
function renderChatHistory(messages, pdfName) {
  if (!chatMessagesEl) return;

  // Update PDF label
  if (pdfLabelEl && pdfName) {
    pdfLabelEl.textContent = "Studying: " + pdfName;
  }

  // If there are messages, hide the welcome placeholder
  if (messages && messages.length > 0) {
    if (welcomeMsgEl) { welcomeMsgEl.style.display = "none"; }

    // Clear previous messages (except welcome)
    var existingRows = chatMessagesEl.querySelectorAll(".message-row");
    existingRows.forEach(function (el) { el.remove(); });

    // Render each message with a small stagger for visual effect
    messages.forEach(function (msg, idx) {
      var row = buildMessageRow(msg);
      row.style.opacity = "0";
      row.style.transform = "translateY(10px)";
      row.style.transition = "opacity 0.3s ease, transform 0.3s ease";
      chatMessagesEl.appendChild(row);

      // Animate in
      setTimeout(function () {
        row.style.opacity = "1";
        row.style.transform = "translateY(0)";
      }, idx * 80);
    });

    // Scroll to the latest message
    setTimeout(scrollToBottom, messages.length * 80 + 100);
  }
}

/**
 * Show the loading spinner.
 */
function showSpinner() {
  if (spinnerEl) { spinnerEl.style.display = "flex"; }
}

/**
 * Hide the loading spinner.
 */
function hideSpinner() {
  if (spinnerEl) { spinnerEl.style.display = "none"; }
}

// ────────────────────────────────────────────────────────────
// Keyboard shortcut – pressing Enter in any future input would
// trigger a send action.  Currently the real input lives in
// Streamlit, so this is a placeholder for extensibility.
// ────────────────────────────────────────────────────────────

document.addEventListener("keydown", function (e) {
  if (e.key === "Enter" && !e.shiftKey) {
    // Placeholder: could post a message to Streamlit via postMessage
  }
});
