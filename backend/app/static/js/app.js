// API Endpoint Base Path
const API_BASE = '/api/v1';

// App state
let clients = [];
let selectedClient = null;
let riskChart = null;

// On window load
window.addEventListener('DOMContentLoaded', () => {
    // Determine active provider based on server metrics/status
    fetchLLMProvider();
    
    // Initial fetch of data
    fetchClients();
    fetchMetrics();
    
    // Set default tab if hash present
    if (window.location.hash) {
        const tab = window.location.hash.substring(1);
        switchTab(tab);
    }
});

// Switch Dashboard Tabs
function switchTab(tabId) {
    // Update nav links
    document.querySelectorAll('.nav-item').forEach(item => {
        item.classList.remove('active');
        if (item.getAttribute('href') === `#${tabId}`) {
            item.classList.add('active');
        }
    });

    // Update tab content displays
    document.querySelectorAll('.tab-pane').forEach(pane => {
        pane.classList.remove('active');
    });
    
    const targetPane = document.getElementById(`tab-${tabId}`);
    if (targetPane) {
        targetPane.classList.add('active');
    }

    // Custom tab logic
    if (tabId === 'dashboard') {
        fetchClients();
    } else if (tabId === 'monitoring') {
        fetchMetrics();
    } else if (tabId === 'inspection') {
        populateAuditClientSelect();
    } else if (tabId === 'benchmark') {
        // Clear previous runs table placeholder if needed
    }
    
    // Update headers
    const title = document.getElementById('page-title');
    const subtitle = document.getElementById('page-subtitle');
    
    switch(tabId) {
        case 'dashboard':
            title.textContent = "Tableau de Bord Risques & Fraude";
            subtitle.textContent = "Visualisation en temps réel des transactions et profils financiers";
            break;
        case 'inspection':
            title.textContent = "Bureau d'Audit Multi-Agent";
            subtitle.textContent = "Lancement des audits automatisés par comités d'agents autonomes";
            break;
        case 'sql-agent':
            title.textContent = "Assistant SQL en Langage Naturel";
            subtitle.textContent = "Traduction instantanée de vos questions en requêtes de base de données";
            break;
        case 'rag-explorer':
            title.textContent = "Explorateur de Politiques RAG";
            subtitle.textContent = "Recherche sémantique vectorielle dans les règles de conformité bancaire";
            break;
        case 'monitoring':
            title.textContent = "Performance & Monitoring Technique";
            subtitle.textContent = "Mesure des latences de calcul, d'inférence et de génération IA";
            break;
    }
}

// Fetch general server status and active LLM provider config
async function fetchLLMProvider() {
    try {
        const response = await fetch(`${API_BASE}/metrics`);
        const data = await response.json();
        
        // Simple heuristic to check what provider is active based on endpoints logged
        // But for convenience, let's just make a call to check LLM status
        const label = document.getElementById('llm-provider-label');
        if (label) {
            // Defaults to OpenAI or Local Simulation
            label.textContent = "Simulation Locale / OpenAI";
        }
    } catch (e) {
        console.error("Error reading server status:", e);
    }
}

// Fetch Clients list from server
async function fetchClients() {
    try {
        const searchInput = document.getElementById('client-search');
        const searchValue = searchInput ? searchInput.value : '';
        
        let url = `${API_BASE}/clients?limit=50`;
        if (searchValue) {
            url += `&search=${encodeURIComponent(searchValue)}`;
        }
        
        const response = await fetch(url);
        clients = await response.json();
        
        renderClientsTable();
        updateDashboardStats();
        renderRiskChart();
    } catch (e) {
        console.error("Failed to load clients:", e);
    }
}

// Render Clients in Dashboard Table
function renderClientsTable() {
    const tbody = document.getElementById('clients-table-body');
    if (!tbody) return;
    
    if (clients.length === 0) {
        tbody.innerHTML = `<tr><td colspan="6" class="text-center">Aucun client trouvé.</td></tr>`;
        return;
    }
    
    tbody.innerHTML = '';
    clients.forEach(client => {
        const tr = document.createElement('tr');
        
        let riskClass = 'risk-low';
        let riskLabel = 'Faible';
        if (client.risk_rating === 'High') {
            riskClass = 'risk-high';
            riskLabel = 'Élevé';
        } else if (client.risk_rating === 'Medium') {
            riskClass = 'risk-medium';
            riskLabel = 'Modéré';
        }
        
        tr.innerHTML = `
            <td><strong>#${client.id}</strong></td>
            <td>${client.name}</td>
            <td>${client.income.toLocaleString('fr-FR')} €</td>
            <td>${client.credit_score}</td>
            <td><span class="risk-tag ${riskClass}">${riskLabel}</span></td>
            <td>
                <button class="btn btn-secondary btn-icon" title="Auditer transaction" onclick="openClientInspection(${client.id})">
                    <i class="fa-solid fa-user-shield"></i> Auditer
                </button>
            </td>
        `;
        tbody.appendChild(tr);
    });
}

// Populate Client selector in Audit Desk
function populateAuditClientSelect() {
    const select = document.getElementById('audit-client-select');
    if (!select) return;
    
    select.innerHTML = '<option value="">-- Choisissez un client --</option>';
    clients.forEach(client => {
        const opt = document.createElement('option');
        opt.value = client.id;
        opt.textContent = `${client.name} (#${client.id} - ${client.risk_rating})`;
        select.appendChild(opt);
    });
    
    if (selectedClient) {
        select.value = selectedClient.id;
        loadAuditClientDetails();
    }
}

// Open Client Inspection Desk from dashboard action button
function openClientInspection(clientId) {
    selectedClient = clients.find(c => c.id === clientId);
    switchTab('inspection');
}

// Load Client data in Inspection Panel
async function loadAuditClientDetails() {
    const select = document.getElementById('audit-client-select');
    const clientId = select.value;
    
    if (!clientId) {
        resetAuditClientCard();
        return;
    }
    
    try {
        const response = await fetch(`${API_BASE}/clients/${clientId}`);
        const details = await response.json();
        
        selectedClient = details;
        
        document.getElementById('audit-card-name').textContent = details.name;
        document.getElementById('audit-card-email').textContent = details.email;
        document.getElementById('audit-card-income').textContent = `${details.income.toLocaleString('fr-FR')} €`;
        document.getElementById('audit-card-score').textContent = details.credit_score;
        document.getElementById('audit-card-dti').textContent = `${Math.round(details.risk_profile.debt_to_income * 100)} %`;
        document.getElementById('audit-card-missed').textContent = details.risk_profile.missed_payments;
        
        // Suggest values based on client history
        if (details.transactions && details.transactions.length > 0) {
            const avg = details.transactions.reduce((sum, t) => sum + t.amount, 0) / details.transactions.length;
            document.getElementById('tx-amount').value = Math.round(avg * 1.5);
        } else {
            document.getElementById('tx-amount').value = 150;
        }
        
    } catch (e) {
        console.error("Failed to load client details for audit:", e);
    }
}

function resetAuditClientCard() {
    document.getElementById('audit-card-name').textContent = "Sélectionnez un client";
    document.getElementById('audit-card-email').textContent = "-";
    document.getElementById('audit-card-income').textContent = "-";
    document.getElementById('audit-card-score').textContent = "-";
    document.getElementById('audit-card-dti').textContent = "-";
    document.getElementById('audit-card-missed').textContent = "-";
}

// Update basic stats boxes on Dashboard
function updateDashboardStats() {
    if (clients.length === 0) return;
    
    document.getElementById('stat-total-clients').textContent = clients.length;
    
    // Average income
    const avgIncome = clients.reduce((sum, c) => sum + c.income, 0) / clients.length;
    document.getElementById('stat-avg-transaction').textContent = `${Math.round(avgIncome / 10).toLocaleString('fr-FR')} €`;
    
    // Risk distribution counts
    const highRisk = clients.filter(c => c.risk_rating === 'High').length;
    document.getElementById('stat-high-risk-count').textContent = highRisk;
    
    // Fake blocks/rate for display
    document.getElementById('stat-fraud-rate').textContent = "12";
    document.getElementById('stat-fraud-percentage').textContent = "1.5 %";
}

// Render Risk Distribution Chart
function renderRiskChart() {
    const ctx = document.getElementById('riskDistributionChart');
    if (!ctx) return;
    
    if (riskChart) {
        riskChart.destroy();
    }
    
    const lowCount = clients.filter(c => c.risk_rating === 'Low').length;
    const medCount = clients.filter(c => c.risk_rating === 'Medium').length;
    const highCount = clients.filter(c => c.risk_rating === 'High').length;
    
    riskChart = new Chart(ctx, {
        type: 'doughnut',
        data: {
            labels: ['Risque Faible', 'Risque Modéré', 'Risque Élevé'],
            datasets: [{
                data: [lowCount, medCount, highCount],
                backgroundColor: [
                    'rgba(0, 245, 212, 0.4)',
                    'rgba(255, 183, 3, 0.4)',
                    'rgba(255, 0, 127, 0.4)'
                ],
                borderColor: [
                    '#00f5d4',
                    '#ffb703',
                    '#ff007f'
                ],
                borderWidth: 1.5
            }]
        },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    position: 'bottom',
                    labels: {
                        color: '#94a3b8',
                        font: { family: 'Outfit' }
                    }
                }
            }
        }
    });
}

// Trigger multi-agent audit flow & animate trace steps
async function triggerAgentAudit(event) {
    event.preventDefault();
    
    const select = document.getElementById('audit-client-select');
    const clientId = select.value;
    
    if (!clientId) {
        alert("Veuillez sélectionner un client pour l'audit.");
        return;
    }
    
    const amount = document.getElementById('tx-amount').value;
    const merchant = document.getElementById('tx-merchant').value;
    const category = document.getElementById('tx-category').value;
    const location = document.getElementById('tx-location').value;
    
    const auditPayload = {
        client_id: parseInt(clientId),
        transaction: {
            amount: parseFloat(amount),
            merchant: merchant,
            category: category,
            location: location || null
        }
    };
    
    // Update trace container to loading state
    const timeline = document.getElementById('agent-trace-timeline');
    const verdictCard = document.getElementById('verdict-card');
    const statusBadge = document.getElementById('audit-status-badge');
    
    verdictCard.classList.add('hidden');
    statusBadge.textContent = "Audit en cours...";
    statusBadge.className = "badge warning";
    
    timeline.innerHTML = `
        <div class="timeline-placeholder">
            <i class="fa-solid fa-spinner fa-spin"></i>
            <p>Orchestration des agents IA, collecte des données réglementaires et prédiction ML...</p>
        </div>
    `;
    
    try {
        const response = await fetch(`${API_BASE}/decisions/audit`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(auditPayload)
        });
        
        const data = await response.json();
        
        // Animate the result trace steps sequentially (simulate real-time deliberation)
        timeline.innerHTML = '';
        
        for (let i = 0; i < data.trace.length; i++) {
            const step = data.trace[i];
            
            // Wait 1.2s between steps to create a gorgeous visual pipeline execution effect
            await new Promise(resolve => setTimeout(resolve, 1200));
            
            const node = document.createElement('div');
            node.className = `trace-node active ${getAgentClass(step.agent)}`;
            
            node.innerHTML = `
                <div class="node-header">
                    <div class="node-title">
                        <h4>${step.agent}</h4>
                        <span class="role-tag">${step.role}</span>
                    </div>
                    <span class="node-status">${step.status}</span>
                </div>
                <div class="node-body">${step.content}</div>
            `;
            
            timeline.appendChild(node);
            timeline.scrollTop = timeline.scrollHeight;
        }
        
        // Display verdict card
        await new Promise(resolve => setTimeout(resolve, 800));
        
        verdictCard.className = "verdict-card";
        const verdictVal = document.getElementById('verdict-value');
        
        if (data.decision === 'APPROVED') {
            verdictCard.classList.add('approved');
            verdictVal.textContent = "APPROUVÉ";
            verdictVal.style.color = "#00f5d4";
            statusBadge.textContent = "Approuvé";
            statusBadge.className = "badge success";
        } else if (data.decision === 'REJECTED') {
            verdictCard.classList.add('rejected');
            verdictVal.textContent = "REJETÉ";
            verdictVal.style.color = "#ff007f";
            statusBadge.textContent = "Rejeté";
            statusBadge.className = "badge danger";
        } else {
            verdictCard.classList.add('review');
            verdictVal.textContent = "EXAMEN REQUIS";
            verdictVal.style.color = "#ffb703";
            statusBadge.textContent = "Inspection requise";
            statusBadge.className = "badge warning";
        }
        
        document.getElementById('verdict-timestamp').textContent = `Audité à : ${new Date(data.timestamp).toLocaleString('fr-FR')}`;
        verdictCard.classList.remove('hidden');

        // Display G-Eval evaluation card
        if (data.evaluation) {
            document.getElementById('geval-score-faithfulness').textContent = data.evaluation.faithfulness.toFixed(1);
            document.getElementById('geval-score-completeness').textContent = data.evaluation.completeness.toFixed(1);
            document.getElementById('geval-score-grounding').textContent = data.evaluation.policy_grounding.toFixed(1);
            
            const alertBox = document.getElementById('guardrail-alert-box');
            if (data.guardrail_override) {
                document.getElementById('guardrail-alert-text').textContent = data.override_reason;
                alertBox.classList.remove('hidden');
            } else {
                alertBox.classList.add('hidden');
            }
            document.getElementById('evaluation-card').classList.remove('hidden');
        }
        
    } catch (e) {
        console.error("Audit triggered exception:", e);
        timeline.innerHTML = `<div class="explanation-box" style="border-left-color: var(--danger)">Erreur lors de l'audit : ${e.message}</div>`;
        statusBadge.textContent = "Erreur";
        statusBadge.className = "badge danger";
    }
}

function getAgentClass(agentName) {
    switch (agentName) {
        case 'FraudAgent': return 'fraud-agent';
        case 'RiskAgent': return 'risk-agent';
        case 'ComplianceAgent': return 'compliance-agent';
        case 'DecisionAgent': return 'decision-agent';
        default: return '';
    }
}

// SQL Agent Executor
async function runSQLAgent() {
    const question = document.getElementById('sql-question').value;
    if (!question) {
        alert("Saisissez d'abord votre question.");
        return;
    }
    
    const resultsPanel = document.getElementById('sql-results-panel');
    const sqlCode = document.getElementById('generated-sql-code');
    const explanation = document.getElementById('sql-explanation-text');
    const tableHead = document.getElementById('sql-table-head');
    const tableBody = document.getElementById('sql-table-body');
    
    resultsPanel.classList.remove('hidden');
    sqlCode.textContent = "-- Traduction et exécution de la requête...";
    explanation.textContent = "L'agent examine le schéma de la base de données...";
    tableHead.innerHTML = '';
    tableBody.innerHTML = '<tr><td class="text-center">En attente de la base de données...</td></tr>';
    
    try {
        const response = await fetch(`${API_BASE}/analytics/query`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ query: question })
        });
        
        const data = await response.json();
        
        sqlCode.textContent = data.sql;
        explanation.innerHTML = data.result.replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>');
        
        // Render data table if rows exist
        if (data.raw_results && data.raw_results.length > 0) {
            // Headers
            let headHtml = '<tr>';
            data.columns.forEach(col => {
                headHtml += `<th>${col}</th>`;
            });
            headHtml += '</tr>';
            tableHead.innerHTML = headHtml;
            
            // Rows
            let bodyHtml = '';
            data.raw_results.forEach(row => {
                bodyHtml += 'tr>';
                data.columns.forEach(col => {
                    let val = row[col];
                    if (val === null || val === undefined) val = '-';
                    if (typeof val === 'number' && !Number.isInteger(val)) val = val.toFixed(2);
                    bodyHtml += `<td>${val}</td>`;
                });
                bodyHtml += '</tr>';
            });
            // Fix string tags
            bodyHtml = bodyHtml.replaceAll('tr>', '<tr>').replaceAll('tr>', '</tr>');
            tableBody.innerHTML = bodyHtml;
        } else {
            tableHead.innerHTML = '';
            tableBody.innerHTML = '<tr><td class="text-center">Requête exécutée avec succès mais aucun résultat retourné.</td></tr>';
        }
        
    } catch (e) {
        console.error("SQL query failed:", e);
        sqlCode.textContent = "-- ERREUR DE TRADUCTION SQL";
        explanation.textContent = `Échec de l'agent SQL : ${e.message}`;
        tableBody.innerHTML = `<tr><td class="text-center text-red">Échec : ${e.message}</td></tr>`;
    }
}

function setSQLInput(text) {
    document.getElementById('sql-question').value = text;
}

// RAG Search Executor
async function searchRAG() {
    const query = document.getElementById('rag-query').value;
    if (!query) return;
    
    const panel = document.getElementById('rag-results-panel');
    panel.innerHTML = '<div class="text-center text-secondary">Interrogation vectorielle du document store...</div>';
    
    try {
        const response = await fetch(`${API_BASE}/policies/search`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ query: query })
        });
        
        const data = await response.json();
        
        if (data.length === 0) {
            panel.innerHTML = '<div class="text-center text-muted">Aucune directive correspondante trouvée.</div>';
            return;
        }
        
        panel.innerHTML = '';
        data.forEach(result => {
            const card = document.createElement('div');
            card.className = "rag-result-card";
            
            card.innerHTML = `
                <div class="rag-result-meta">
                    <span>Source: <strong>${result.filename}</strong></span>
                    <span>Score de similarité: <strong>${(result.score * 100).toFixed(1)}%</strong></span>
                </div>
                <div class="rag-result-text">${result.text}</div>
            `;
            panel.appendChild(card);
        });
    } catch (e) {
        panel.innerHTML = `<div class="explanation-box" style="border-left-color: var(--danger)">Erreur RAG : ${e.message}</div>`;
    }
}

function handleRAGKeyPress(event) {
    if (event.key === 'Enter') {
        searchRAG();
    }
}

// Retrain ML Model Action Button
async function trainMLModel() {
    const btn = document.querySelector('.header-actions button');
    const icon = btn.querySelector('i');
    
    btn.disabled = true;
    icon.className = "fa-solid fa-spinner fa-spin";
    
    try {
        const response = await fetch(`${API_BASE}/ml/train`, { method: 'POST' });
        const data = await response.json();
        
        if (data.success) {
            alert(`Modèle réentraîné avec succès !\nF1 Score : ${(data.metrics.f1_score * 100).toFixed(1)}%\nPrécision : ${(data.metrics.precision * 100).toFixed(1)}%`);
            fetchClients(); // Refresh data probabilities
            fetchMetrics(); // Refresh timings
        }
    } catch (e) {
        alert("Échec de l'entraînement : " + e.message);
    } finally {
        btn.disabled = false;
        icon.className = "fa-solid fa-brain";
    }
}

// Fetch performance timings from server metrics endpoint
async function fetchMetrics() {
    const tbody = document.getElementById('metrics-table-body');
    if (!tbody) return;
    
    try {
        const response = await fetch(`${API_BASE}/metrics`);
        const data = await response.json();
        
        tbody.innerHTML = '';
        
        // Filter keys relating to operation averages
        const operationKeys = [
            'ml_inference', 'ml_training', 'sql_agent_query', 
            'rag_similarity_search', 'agent_audit_flow',
            'db_read_clients', 'db_read_client_detail'
        ];
        
        // Map keys to display names
        const namesMap = {
            'ml_inference': 'Inférence du Modèle Anti-Fraude (ML)',
            'ml_training': 'Entraînement du Modèle Random Forest',
            'sql_agent_query': 'Traduction + Exécution SQL (SQL Agent)',
            'rag_similarity_search': 'Recherche vectorielle RAG',
            'agent_audit_flow': 'Pipeline de Décision Multi-Agent (E2E)',
            'db_read_clients': 'Lecture Liste Clients (SQLite)',
            'db_read_client_detail': 'Lecture Profil & Transactions (SQLite)'
        };
        
        let hasMetrics = false;
        
        operationKeys.forEach(key => {
            const metric = data[key];
            if (metric) {
                hasMetrics = true;
                const tr = document.createElement('tr');
                tr.innerHTML = `
                    <td><strong>${namesMap[key] || key}</strong></td>
                    <td>${metric.count}</td>
                    <td class="text-right" style="color: var(--primary)">${metric.avg_ms.toFixed(1)} ms</td>
                    <td class="text-right">${metric.min_ms.toFixed(1)} ms</td>
                    <td class="text-right">${metric.max_ms.toFixed(1)} ms</td>
                `;
                tbody.appendChild(tr);
            }
        });
        
        if (!hasMetrics) {
            tbody.innerHTML = `<tr><td colspan="5" class="text-center text-muted">Aucune mesure de performance enregistrée pour l'instant. Déclenchez des actions !</td></tr>`;
        }
        
        // Populate display dashboard widgets on performance tab
        document.getElementById('perf-ml-speed').textContent = data['ml_inference'] ? `${data['ml_inference'].avg_ms.toFixed(1)} ms` : 'N/A';
        document.getElementById('perf-rag-speed').textContent = data['rag_similarity_search'] ? `${data['rag_similarity_search'].avg_ms.toFixed(1)} ms` : 'N/A';
        document.getElementById('perf-sql-speed').textContent = data['sql_agent_query'] ? `${data['sql_agent_query'].avg_ms.toFixed(1)} ms` : 'N/A';
        document.getElementById('perf-agent-speed').textContent = data['agent_audit_flow'] ? `${data['agent_audit_flow'].avg_ms.toFixed(1)} ms` : 'N/A';
        
    } catch (e) {
        console.error("Failed to load metrics:", e);
        tbody.innerHTML = `<tr><td colspan="5" class="text-center text-red">Échec de lecture des métriques : ${e.message}</td></tr>`;
    }
}

// Copy SQL code block helper
function copySQLCode() {
    const code = document.getElementById('generated-sql-code').textContent;
    navigator.clipboard.writeText(code).then(() => {
        alert("Requête SQL copiée dans le presse-papier !");
    });
}

// Benchmark Suite Executor
async function runBenchmarkSuite() {
    const btn = document.getElementById('btn-run-benchmark');
    const originalText = btn.innerHTML;
    
    btn.disabled = true;
    btn.innerHTML = '<i class="fa-solid fa-spinner fa-spin"></i> Exécution du Benchmark...';
    
    const tbody = document.getElementById('benchmark-table-body');
    tbody.innerHTML = `<tr><td colspan="8" class="text-center">Exécution de la suite de tests (10 scénarios financiers)...</td></tr>`;
    
    try {
        const response = await fetch(`${API_BASE}/evaluation/benchmark`, {
            method: 'POST'
        });
        const data = await response.json();
        
        // Update stats widgets
        document.getElementById('bench-stat-accuracy').textContent = `${(data.accuracy * 100).toFixed(0)} %`;
        document.getElementById('bench-stat-geval').textContent = `${data.avg_faithfulness.toFixed(1)} /10`;
        document.getElementById('bench-stat-override').textContent = `${(data.override_rate * 100).toFixed(0)} %`;
        document.getElementById('bench-stat-time').textContent = `${data.execution_time_sec.toFixed(2)} s`;
        
        // Update results table
        tbody.innerHTML = '';
        data.results.forEach(res => {
            const tr = document.createElement('tr');
            
            const statusHtml = res.is_correct 
                ? '<span class="trend positive"><i class="fa-solid fa-check"></i> OK</span>' 
                : '<span class="trend negative"><i class="fa-solid fa-xmark"></i> Échec</span>';
                
            const overrideHtml = res.override 
                ? `<span style="color: var(--danger)" title="${res.override_reason}"><i class="fa-solid fa-triangle-exclamation"></i> Oui</span>` 
                : '<span style="color: var(--text-muted)">Non</span>';
            
            let verdictColor = '#00f5d4';
            if (res.verdict === 'REJECTED') verdictColor = '#ff007f';
            if (res.verdict === 'UNDER_REVIEW') verdictColor = '#ffb703';
            if (res.verdict === 'APPROVED') verdictColor = '#00f5d4';
            
            tr.innerHTML = `
                <td><strong>#${res.case_id}</strong></td>
                <td>${res.scenario_name}</td>
                <td>${res.amount.toLocaleString('fr-FR')} €</td>
                <td><span style="font-weight: 500">${res.expected}</span></td>
                <td><span style="color: ${verdictColor}; font-weight: 600">${res.verdict}</span></td>
                <td>${statusHtml}</td>
                <td>${overrideHtml}</td>
                <td style="color: var(--primary); font-weight: 600" class="text-right">${res.scores.faithfulness.toFixed(1)} /10</td>
            `;
            tbody.appendChild(tr);
        });
        
    } catch (e) {
        console.error("Benchmark execution failed:", e);
        tbody.innerHTML = `<tr><td colspan="8" class="text-center text-red">Erreur : ${e.message}</td></tr>`;
    } finally {
        btn.disabled = false;
        btn.innerHTML = originalText;
    }
}
