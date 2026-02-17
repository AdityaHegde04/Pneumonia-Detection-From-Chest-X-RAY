let uploadedFile = null;

// Particles
function createParticles() {
  const container = document.querySelector('.particle-container');
  for (let i = 0; i < 50; i++) {
    const particle = document.createElement('span');
    particle.classList.add('particle');
    particle.style.left = `${Math.random() * 100}vw`;
    particle.style.top = `${Math.random() * 100}vh`;
    particle.style.animationDuration = `${5 + Math.random() * 5}s`;
    particle.style.opacity = Math.random();
    container.appendChild(particle);
  }
}

// File input
const fileInput = document.getElementById('fileInput');
if (fileInput) {
  fileInput.addEventListener('change', (e) => {
    if (e.target.files.length > 0) {
      uploadedFile = e.target.files[0];
      document.getElementById('uploadContent').innerHTML = `<p>📂 ${uploadedFile.name}</p>`;
      document.getElementById('analyzeBtn').classList.remove('hidden');
    }
  });
}

// Drag drop
const uploadArea = document.getElementById('uploadArea');
if (uploadArea) {
  uploadArea.addEventListener('dragover', (e) => {
    e.preventDefault();
    uploadArea.classList.add('dragover');
  });
  uploadArea.addEventListener('dragleave', () => uploadArea.classList.remove('dragover'));
  uploadArea.addEventListener('drop', (e) => {
    e.preventDefault();
    uploadArea.classList.remove('dragover');
    if (e.dataTransfer.files.length > 0) {
      uploadedFile = e.dataTransfer.files[0];
      document.getElementById('uploadContent').innerHTML = `<p>📂 ${uploadedFile.name}</p>`;
      document.getElementById('analyzeBtn').classList.remove('hidden');
    }
  });
}

// Start analysis (dummy)
function startAnalysis() {
  if (!uploadedFile) return;
  document.getElementById('analyzeBtn').classList.add('hidden');
  document.getElementById('loadingContainer').classList.remove('hidden');

  setTimeout(() => {
    document.getElementById('loadingContainer').classList.add('hidden');
    document.getElementById('resultsContainer').classList.remove('hidden');

    const outcomes = [
      { label: "Normal", class: "result-normal", confidence: "96%" },
      { label: "Pneumonia Detected", class: "result-pneumonia", confidence: "88%" },
      { label: "Suspicious - Retest Needed", class: "result-suspicious", confidence: "75%" }
    ];
    const randomResult = outcomes[Math.floor(Math.random() * outcomes.length)];

    document.getElementById('resultContent').innerHTML = `
      <span class="result-badge ${randomResult.class}">${randomResult.label}</span>
      <p>Confidence: ${randomResult.confidence}</p>
    `;
  }, 3000);
}

createParticles();
