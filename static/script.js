document.getElementById("predictForm").addEventListener("submit", async (e) => {
    e.preventDefault();

    const driver_name = document.getElementById("driver_name").value.toLowerCase();
    const circuit_name = document.getElementById("circuit_name").value.toLowerCase();
    const qualify_pos = parseInt(document.getElementById("qualify_pos").value);

    const resultDiv = document.getElementById("result");
    resultDiv.textContent = "Predicting... 🏁";

    try {
        const response = await fetch("http://127.0.0.1:8000/predict", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ driver_name, circuit_name, qualify_pos })
        });

        if (!response.ok) {
            const error = await response.json();
            throw new Error(error.detail || "Prediction failed");
        }

        const data = await response.json();
        resultDiv.textContent = `🏆 Predicted Finish Position: ${data.prediction}`;
    } catch (error) {
        resultDiv.textContent = `❌ Error: ${error.message}`;
    }
});
