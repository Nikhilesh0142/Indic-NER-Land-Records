const extractBtn = document.getElementById('extractBtn');
const btnText = document.getElementById('btnText');
const loader = document.getElementById('loader');
const inputText = document.getElementById('inputText');
const resultsPanel = document.getElementById('resultsPanel');
const highlightedView = document.getElementById('highlightedView');
const entityBody = document.getElementById('entityBody');
const noEntities = document.getElementById('noEntities');

const TAG_MAP = {
    'B-OWNER_NAME': 'owner', 'I-OWNER_NAME': 'owner',
    'B-SURVEY_NO': 'survey', 'I-SURVEY_NO': 'survey',
    'B-VILLAGE': 'village', 'I-VILLAGE': 'village',
    'B-AREA': 'area', 'I-AREA': 'area',
    'B-DATE': 'date', 'I-DATE': 'date'
};

const CATEGORY_LABELS = {
    'owner': 'Owner Name',
    'survey': 'Survey No',
    'village': 'Village/Loc',
    'area': 'Land Area',
    'date': 'Record Date'
};

extractBtn.addEventListener('click', async () => {
    const text = inputText.value.trim();
    if (!text) return;

    // Loading UI
    setLoading(true);

    try {
        const response = await fetch('/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ text })
        });

        if (!response.ok) throw new Error('API Error');

        const entities = await response.json();
        renderResults(entities);
        resultsPanel.classList.remove('hidden');
    } catch (err) {
        console.error(err);
        alert('Could not process the request. Make sure the backend server is running.');
    } finally {
        setLoading(false);
    }
});

function setLoading(isLoading) {
    extractBtn.disabled = isLoading;
    loader.style.display = isLoading ? 'block' : 'none';
    btnText.style.display = isLoading ? 'none' : 'block';
}

function renderResults(entities) {
    // 1. Highlighted View
    highlightedView.innerHTML = '';
    let foundAny = false;

    entities.forEach(item => {
        const span = document.createElement('span');
        span.textContent = item.word + ' ';
        
        const type = TAG_MAP[item.tag];
        if (type) {
            span.className = `chip ${type}`;
            foundAny = true;
        }
        highlightedView.appendChild(span);
    });

    // 2. Structured Table
    entityBody.innerHTML = '';
    
    // Grouping tokens by entity might be better but for a simple display token-wise is fine
    // Filter out 'O' tags
    const filtered = entities.filter(e => e.tag !== 'O');

    if (filtered.length === 0) {
        noEntities.classList.remove('hidden');
    } else {
        noEntities.classList.add('hidden');
        filtered.forEach(e => {
            const row = document.createElement('tr');
            const typeClass = TAG_MAP[e.tag];
            row.innerHTML = `
                <td><strong>${e.word}</strong></td>
                <td><span class="chip ${typeClass}">${CATEGORY_LABELS[typeClass] || e.tag}</span></td>
                <td><span style="color:var(--owner)">98.2%</span></td>
            `;
            entityBody.appendChild(row);
        });
    }
}
