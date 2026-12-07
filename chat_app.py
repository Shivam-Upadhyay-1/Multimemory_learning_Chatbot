import json
import atexit
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import urlparse

import os

from conversation_history import ConversationHistory


HOST = "127.0.0.1"
PORT = 8501

# Backend flag (P10): MEMORY_BACKEND=rag (default, Grok + typed memory RAG) or legacy (Ollama pipeline).
BACKEND = os.getenv("MEMORY_BACKEND", "rag").lower()
if BACKEND == "legacy":
    from cognitive_runtime import CognitiveRuntime
    runtime = CognitiveRuntime()
    MODEL_LABEL = "qwen3.5:4b (Ollama, legacy)"
else:
    from memory.web_adapter import RagWebRuntime
    runtime = RagWebRuntime()
    MODEL_LABEL = f"{runtime.model} (Grok API, RAG memory)"
history_store = ConversationHistory()
atexit.register(runtime.close)
atexit.register(history_store.close)


HTML = r"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Cognitive AI | Memory Chat</title>

<style>
* { box-sizing: border-box; }

body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    background: #10131b;
    color: #e9edf5;
}

.app {
    display: flex;
    min-height: 100vh;
}

.sidebar {
    width: 270px;
    background: #171c27;
    border-right: 1px solid #2a3040;
    padding: 25px 20px;
}

.logo {
    font-size: 19px;
    font-weight: 700;
    margin-bottom: 8px;
}

.subtitle {
    color: #929caf;
    font-size: 12px;
    margin-bottom: 35px;
}

.stat {
    background: #202737;
    border: 1px solid #30394c;
    border-radius: 12px;
    padding: 15px;
    margin-bottom: 12px;
}

.stat-label {
    color: #a3aec1;
    font-size: 12px;
}

.stat-value {
    font-size: 25px;
    font-weight: 700;
    margin-top: 7px;
}

.status {
    color: #6de0a3;
    font-size: 12px;
    margin-top: 25px;
}

.main {
    flex: 1;
    display: flex;
    flex-direction: column;
    max-width: 1100px;
    margin: auto;
    height: 100vh;
}

.header {
    padding: 22px 30px;
    border-bottom: 1px solid #2a3040;
    font-weight: 600;
}

.header small {
    display: block;
    color: #929caf;
    font-weight: 400;
    margin-top: 5px;
}

.chat {
    flex: 1;
    overflow-y: auto;
    padding: 25px 7%;
}

.welcome {
    text-align: center;
    margin: 70px auto;
    max-width: 500px;
}

.welcome h2 {
    font-size: 28px;
}

.welcome p {
    color: #a3aec1;
    line-height: 1.6;
}

.message {
    margin: 18px 0;
    display: flex;
    flex-direction: column;
}

.user { align-items: flex-end; }
.assistant { align-items: flex-start; }

.bubble {
    max-width: 80%;
    padding: 14px 17px;
    border-radius: 15px;
    line-height: 1.6;
    white-space: pre-wrap;
    overflow-wrap: anywhere;
}

.user .bubble {
    background: #4659a8;
    color: white;
    border-bottom-right-radius: 4px;
}

.assistant .bubble {
    background: #202737;
    border: 1px solid #30394c;
    border-bottom-left-radius: 4px;
}

.details {
    width: 100%;
    max-width: 80%;
    margin-top: 10px;
    background: #171c27;
    border: 1px solid #30394c;
    border-radius: 12px;
    padding: 14px;
}

.details summary {
    cursor: pointer;
    color: #aebce0;
    font-size: 13px;
}

.memory {
    background: #202737;
    padding: 12px;
    border-radius: 9px;
    margin-top: 10px;
    font-size: 13px;
    line-height: 1.5;
}

.memory-id {
    color: #8996ad;
    font-size: 10px;
    margin-top: 7px;
    overflow-wrap: anywhere;
}

.feedback {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;
    margin-top: 9px;
}

.feedback button {
    background: #303b50;
    color: #dce5f5;
    border: 0;
    border-radius: 6px;
    padding: 6px 9px;
    cursor: pointer;
    font-size: 11px;
}

.feedback button:hover {
    background: #4659a8;
}

.input-area {
    padding: 18px 7% 25px;
    border-top: 1px solid #2a3040;
}

.input-row {
    display: flex;
    gap: 10px;
}

input {
    flex: 1;
    min-width: 0;
    background: #202737;
    color: white;
    border: 1px solid #39445a;
    border-radius: 12px;
    padding: 15px;
    font-size: 14px;
    outline: none;
}

input:focus {
    border-color: #7188e8;
}

.send {
    background: #586bd0;
    color: white;
    border: 0;
    border-radius: 12px;
    padding: 0 23px;
    font-weight: 600;
    cursor: pointer;
}

.send:disabled {
    opacity: 0.5;
    cursor: wait;
}

.hint {
    color: #78859b;
    font-size: 11px;
    margin-top: 10px;
}

.typing {
    color: #aab5c8;
    font-size: 13px;
    margin: 12px 0;
}

.error {
    color: #ff9b9b;
    font-size: 13px;
    margin-top: 10px;
}

@media(max-width: 700px) {
    .sidebar { display: none; }
    .chat { padding: 20px 15px; }
    .input-area { padding: 15px; }
    .bubble, .details { max-width: 95%; }
}
</style>
</head>

<body>
<div class="app">

    <aside class="sidebar">
        <div class="logo">Cognitive AI</div>
        <div class="subtitle">Cognitive Memory RAG · typed attention</div>

        <div class="stat">
            <div class="stat-label">Total Memories</div>
            <div class="stat-value" id="totalMemories">-</div>
        </div>

        <div class="stat">
            <div class="stat-label">Active Memories</div>
            <div class="stat-value" id="activeMemories">-</div>
        </div>

        <div class="status">● Cognitive runtime connected</div>
        <div class="hint">Model: __MODEL_LABEL__</div>
        <div class="hint">Memory: __MEMORY_LABEL__</div>
    </aside>

    <main class="main">
        <div class="header">
            Real-Time Cognitive Chat
            <small>Ask questions directly. The system retrieves and learns from relevant information.</small>
        </div>

        <section class="chat" id="chat">
            <div class="welcome" id="welcome">
                <h2>Your Cognitive Assistant</h2>
                <p>
                    Start a conversation. The system can retrieve relevant
                    information from previous interactions and form new memories
                    from information you share.
                </p>
            </div>
        </section>

        <div class="input-area">
            <form class="input-row" id="chatForm">
                <input
                    id="messageInput"
                    type="text"
                    placeholder="Ask something or tell me about yourself..."
                    autocomplete="off"
                    required
                >
                <button class="send" id="sendButton" type="submit">Send</button>
            </form>
            <div class="hint">
                Press Enter to send. Memory formation uses information from your messages.
            </div>
            <div class="error" id="error"></div>
        </div>
    </main>

</div>

<script>
const chat = document.getElementById("chat");
const form = document.getElementById("chatForm");
const input = document.getElementById("messageInput");
const sendButton = document.getElementById("sendButton");
const errorBox = document.getElementById("error");

function scrollDown() {
    chat.scrollTop = chat.scrollHeight;
}

function addMessage(role, text) {
    const wrapper = document.createElement("div");
    wrapper.className = "message " + role;

    const bubble = document.createElement("div");
    bubble.className = "bubble";
    bubble.textContent = text;

    wrapper.appendChild(bubble);
    chat.appendChild(wrapper);
    scrollDown();

    return wrapper;
}

function addRuntimeDetails(wrapper, result) {
    const details = document.createElement("details");
    details.className = "details";

    const summary = document.createElement("summary");
    summary.textContent =
        "Memory activity · " +
        (result.retrieved_memories || []).length +
        " memories retrieved";

    details.appendChild(summary);

    const memories = result.retrieved_memories || [];

    if (memories.length === 0) {
        const item = document.createElement("div");
        item.className = "memory";
        item.textContent = "No relevant memories were retrieved.";
        details.appendChild(item);
    }

    memories.forEach(memory => {
        const item = document.createElement("div");
        item.className = "memory";

        const content = document.createElement("div");
        content.textContent = memory.content;
        item.appendChild(content);

        const score = document.createElement("div");
        score.className = "memory-id";
        score.textContent = ("cited" in memory)
            ? "Attention score: " + Number(memory.similarity || 0).toFixed(2) +
              (memory.cited ? " · cited in answer" : "")
            : "Similarity: " + (Number(memory.similarity || 0) * 100).toFixed(1) + "%";
        item.appendChild(score);

        const id = document.createElement("div");
        id.className = "memory-id";
        id.textContent = "ID: " + memory.memory_id;
        item.appendChild(id);

        const types = document.createElement("div");
        types.className = "memory-id";
        types.textContent =
            "Types: " + (memory.memory_types || []).join(", ");
        item.appendChild(types);

        const controls = document.createElement("div");
        controls.className = "feedback";

        ["confirm", "irrelevant", "correct", "forget"].forEach(type => {
            const button = document.createElement("button");
            button.type = "button";
            button.textContent = type;
            button.addEventListener("click", () => sendFeedback(memory.memory_id, type));
            controls.appendChild(button);
        });

        item.appendChild(controls);
        details.appendChild(item);
    });

    const formation = document.createElement("div");
    formation.className = "memory";

    const heading = document.createElement("strong");
    heading.textContent = (result.formation_result && "trace_id" in result.formation_result)
        ? "Save receipt & retrieval trace"
        : "Memory formation result";
    formation.appendChild(heading);

    const resultText = document.createElement("pre");
    resultText.style.whiteSpace = "pre-wrap";
    resultText.style.fontSize = "12px";
    resultText.textContent = JSON.stringify(
        result.formation_result || {},
        null,
        2
    );
    formation.appendChild(resultText);

    details.appendChild(formation);
    wrapper.appendChild(details);
    scrollDown();
}

async function sendFeedback(memoryId, type) {
    let content = null;

    if (type === "correct") {
        content = prompt("Enter the corrected memory:");
        if (!content || !content.trim()) return;
    }

    try {
        const response = await fetch("/feedback", {
            method: "POST",
            headers: {"Content-Type": "application/json"},
            body: JSON.stringify({
                memory_id: memoryId,
                feedback_type: type,
                feedback_content: content
            })
        });

        const data = await response.json();

        if (!response.ok) throw new Error(data.error || "Feedback failed");

        alert("Feedback recorded.");
        refreshStats();
    } catch (error) {
        alert("Feedback error: " + error.message);
    }
}

async function refreshStats() {
    try {
        const response = await fetch("/stats");
        const data = await response.json();

        document.getElementById("totalMemories").textContent =
            data.total ?? "-";

        document.getElementById("activeMemories").textContent =
            data.active ?? "-";
    } catch (error) {
        console.error(error);
    }
}

form.addEventListener("submit", async event => {
    event.preventDefault();

    const message = input.value.trim();
    if (!message) return;

    document.getElementById("welcome")?.remove();
    errorBox.textContent = "";

    addMessage("user", message);

    input.value = "";
    input.disabled = true;
    sendButton.disabled = true;
    sendButton.textContent = "Thinking...";

    const typing = document.createElement("div");
    typing.className = "typing";
    typing.textContent = "Cognitive AI is processing your message...";
    chat.appendChild(typing);
    scrollDown();

    try {
        const response = await fetch("/chat", {
            method: "POST",
            headers: {"Content-Type": "application/json"},
            body: JSON.stringify({message})
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.error || "Request failed");
        }

        typing.remove();

        const assistantMessage = addMessage("assistant", data.response);
        addRuntimeDetails(assistantMessage, data);

        await refreshStats();

    } catch (error) {
        typing.remove();
        errorBox.textContent = "Error: " + error.message;
    } finally {
        input.disabled = false;
        sendButton.disabled = false;
        sendButton.textContent = "Send";
        input.focus();
    }
});


async function loadHistory() {
    try {
        const response = await fetch("/history");
        const messages = await response.json();

        if (!response.ok) {
            throw new Error("Could not load conversation history");
        }

        if (messages.length > 0) {
            document.getElementById("welcome")?.remove();
        }

        messages.forEach(message => {
            if (message.role === "user") {
                addMessage("user", message.content);
            } else if (message.role === "assistant") {
                const wrapper = addMessage("assistant", message.content);

                if (message.metadata) {
                    addRuntimeDetails(wrapper, message.metadata);
                }
            }
        });

        scrollDown();

    } catch (error) {
        errorBox.textContent = "History loading error: " + error.message;
    }
}

loadHistory();
refreshStats();
</script>
</body>
</html>
"""


class ChatHandler(BaseHTTPRequestHandler):

    def send_json(self, data, status=200):
        body = json.dumps(data, default=str).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = urlparse(self.path).path

        if path == "/":
            body = (HTML.replace("__MODEL_LABEL__", MODEL_LABEL)
                    .replace("__MEMORY_LABEL__", "SQLite + Qdrant (typed RAG)" if BACKEND != "legacy"
                             else "Persistent SQLite (legacy)")).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return

        if path == "/history":
            try:
                self.send_json(history_store.get_messages())
            except Exception as error:
                self.send_json({"error": str(error)}, 500)
            return

        if path == "/stats":
            try:
                counts = runtime.memory_store.get_memory_count()
                self.send_json(counts)
            except Exception as error:
                self.send_json({"error": str(error)}, 500)
            return

        self.send_json({"error": "Not found"}, 404)

    def do_POST(self):
        path = urlparse(self.path).path

        try:
            length = int(self.headers.get("Content-Length", "0"))

            if length <= 0 or length > 1_000_000:
                self.send_json({"error": "Invalid request size"}, 400)
                return

            data = json.loads(self.rfile.read(length).decode("utf-8"))

            if path == "/chat":
                message = str(data.get("message", "")).strip()

                if not message:
                    self.send_json({"error": "Message cannot be empty"}, 400)
                    return

                history_store.save_message("user", message)
                result = runtime.process_message(message)
                history_store.save_message(
                    "assistant",
                    result["response"],
                    metadata={
                        "retrieved_memories": result.get("retrieved_memories", []),
                        "formation_result": result.get("formation_result", {})
                    }
                )
                self.send_json(result)
                return

            if path == "/feedback":
                memory_id = str(data.get("memory_id", "")).strip()
                feedback_type = str(data.get("feedback_type", "")).strip()
                feedback_content = data.get("feedback_content")

                if not memory_id:
                    self.send_json({"error": "Memory ID is required"}, 400)
                    return

                result = runtime.provide_feedback(
                    memory_id=memory_id,
                    feedback_type=feedback_type,
                    feedback_content=feedback_content
                )

                self.send_json({"result": result})
                return

            self.send_json({"error": "Not found"}, 404)

        except Exception as error:
            self.send_json({"error": str(error)}, 500)

    def log_message(self, format, *args):
        print("[Chat Server]", format % args)


if __name__ == "__main__":
    server = HTTPServer((HOST, PORT), ChatHandler)

    print("\n" + "=" * 55)
    print("BIO-INSPIRED COGNITIVE AI")
    print("=" * 55)
    print(f"Chat interface: http://{HOST}:{PORT}")
    print(f"Model: {MODEL_LABEL}")
    print(f"Memory backend: {BACKEND}")
    print("Press Ctrl+C to stop the server.")
    print("=" * 55 + "\n")

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping Cognitive AI...")
    finally:
        server.server_close()
        runtime.close()
        print("Cognitive AI stopped.")
