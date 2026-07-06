const form = document.getElementById("spam-form");
const button = document.getElementById("predict-btn");
const loader = document.getElementById("loader");
const resultCard = document.getElementById("result");
const resultTitle = document.getElementById("result-title");
const resultText = document.getElementById("result-text");
const confidence = document.getElementById("confidence");
const resultBadge = document.getElementById("result-badge");
const statusPill = document.getElementById("status-pill");
const spamScore = document.getElementById("spam-score");
const suspiciousWords = document.getElementById("suspicious-words");
const wordCount = document.getElementById("word-count");
const insightBox = document.getElementById("insight-box");
const messageInput = document.getElementById("message");
const charCounter = document.getElementById("char-counter");

function updateCounter() {
    const count = messageInput.value.length;
    charCounter.textContent = `${count} / 4000 characters`;
}

messageInput.addEventListener("input", updateCounter);
updateCounter();

form.addEventListener("submit", async (event) => {
    event.preventDefault();

    const message = messageInput.value.trim();
    if (!message) {
        alert("Please enter an email message before predicting.");
        return;
    }

    loader.classList.remove("hidden");
    resultCard.classList.add("hidden");
    button.disabled = true;

    try {
        const response = await fetch("/predict", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ message })
        });

        const data = await response.json();
        if (!response.ok) {
            throw new Error(data.error || "Prediction failed.");
        }

        const isSpam = data.is_spam === true;
        resultTitle.textContent = data.label;
        resultText.textContent = data.summary;
        confidence.textContent = `Confidence: ${data.confidence}% • ${data.insight}`;
        spamScore.textContent = `${data.spam_probability}%`;
        suspiciousWords.textContent = data.suspicious_terms.length ? data.suspicious_terms.join(", ") : "None";
        wordCount.textContent = data.word_count;
        insightBox.innerHTML = `<strong>Reason:</strong> ${data.insight}`;

        resultCard.classList.remove("hidden");
        resultCard.classList.remove("safe", "spam");
        resultCard.classList.add(isSpam ? "spam" : "safe");
        resultTitle.style.color = isSpam ? "#ef4444" : "#22c55e";
        resultBadge.textContent = isSpam ? "Likely Spam" : "Looks Safe";
        resultBadge.className = `result-badge ${isSpam ? "spam" : "safe"}`;
        statusPill.textContent = isSpam ? "Needs caution" : "Green light";
        statusPill.className = `status-pill ${isSpam ? "spam" : "safe"}`;
    } catch (error) {
        resultTitle.textContent = "Error";
        resultText.textContent = error.message;
        confidence.textContent = "";
        spamScore.textContent = "--";
        suspiciousWords.textContent = "--";
        wordCount.textContent = "--";
        insightBox.innerHTML = "";
        resultCard.classList.remove("hidden");
        resultCard.classList.remove("safe", "spam");
        resultCard.style.borderColor = "#f59e0b";
        resultTitle.style.color = "#f59e0b";
        resultBadge.textContent = "Prediction";
        resultBadge.className = "result-badge";
        statusPill.textContent = "Retry";
        statusPill.className = "status-pill";
    } finally {
        loader.classList.add("hidden");
        button.disabled = false;
    }
});
