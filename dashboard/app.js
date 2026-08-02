// RA Patient Stratification Dashboard Application Logic

let dashboardData = null;
let activeProjection = 'umap'; // 'umap' or 'pca'
let chart = null;

// DOM Elements
const patientSelect = document.getElementById('patient-select');
const valPid = document.getElementById('val-pid');
const valAge = document.getElementById('val-age');
const valGender = document.getElementById('val-gender');
const valBmi = document.getElementById('val-bmi');
const valSmoke = document.getElementById('val-smoke');
const valFamily = document.getElementById('val-family');

const valDas28 = document.getElementById('val-das28');
const valPain = document.getElementById('val-pain');
const valStiffness = document.getElementById('val-stiffness');
const valJoints = document.getElementById('val-joints');
const valEsr = document.getElementById('val-esr');
const valCrp = document.getElementById('val-crp');

const valSubtypeBadge = document.getElementById('val-subtype-badge');
const valSubtypeLabel = document.getElementById('val-subtype-label');
const valCohortSize = document.getElementById('val-cohort-size');
const valSerology = document.getElementById('val-serology');
const valMedication = document.getElementById('val-medication');

const explanationContainer = document.getElementById('explanation-container');
const importanceContainer = document.getElementById('importance-container');

const btnUmap = document.getElementById('btn-umap');
const btnPca = document.getElementById('btn-pca');

// Load pipeline outputs data
async function loadDashboardData() {
    try {
        const response = await fetch('../outputs/dashboard_data.json');
        if (!response.ok) {
            throw new Error(`HTTP error! status: ${response.status}`);
        }
        dashboardData = await response.json();
        initializeDashboard();
    } catch (error) {
        console.error('Failed to load dashboard data:', error);
        explanationContainer.innerHTML = `<p class="placeholder-text" style="color: var(--danger);">Failed to load dashboard data. Please run 'python scripts/train.py' first.</p>`;
    }
}

// Initialise UI controls
function initializeDashboard() {
    // 1. Populate patient select dropdown
    patientSelect.innerHTML = '';
    
    // Sort patients by ID
    const sortedPatients = [...dashboardData.patients].sort((a, b) => a.patient_id.localeCompare(b.patient_id));
    
    sortedPatients.forEach(p => {
        const opt = document.createElement('option');
        opt.value = p.patient_id;
        opt.textContent = p.patient_id;
        patientSelect.appendChild(opt);
    });

    // 2. Setup selectors event listener
    patientSelect.addEventListener('change', (e) => {
        updatePatientProfile(e.target.value);
    });

    // 3. Setup UMAP/PCA toggle buttons
    btnUmap.addEventListener('click', () => {
        btnUmap.classList.add('btn-active');
        btnPca.classList.remove('btn-active');
        activeProjection = 'umap';
        updateScatterPlot(patientSelect.value);
    });

    btnPca.addEventListener('click', () => {
        btnPca.classList.add('btn-active');
        btnUmap.classList.remove('btn-active');
        activeProjection = 'pca';
        updateScatterPlot(patientSelect.value);
    });

    // 4. Render feature importances
    renderFeatureImportance();

    // 5. Select first patient by default
    if (sortedPatients.length > 0) {
        patientSelect.value = sortedPatients[0].patient_id;
        updatePatientProfile(sortedPatients[0].patient_id);
    }
}

// Update UI panel values for a selected patient ID
function updatePatientProfile(patientId) {
    const patient = dashboardData.patients.find(p => p.patient_id === patientId);
    const assignment = dashboardData.cluster_assignments.find(a => a.patient_id === patientId);
    const explanation = dashboardData.explanations[patientId];
    
    if (!patient || !assignment || !explanation) return;

    const clusterId = assignment.cluster.toString();
    const summary = dashboardData.summaries[clusterId];

    // Populate Demographics
    valPid.textContent = patient.patient_id;
    valAge.textContent = `${patient.age} years`;
    valGender.textContent = patient.gender;
    valBmi.textContent = patient.bmi;
    valSmoke.textContent = patient.smoking_status;
    valFamily.textContent = `Family History: ${patient.family_history}`;

    // Populate Severity & Labs
    valDas28.textContent = patient.das28;
    valPain.textContent = `${patient.pain_score}/10`;
    valStiffness.textContent = `${patient.morning_stiffness_minutes} min`;
    valJoints.textContent = `Tender: ${patient.tender_joint_count} | Swollen: ${patient.swollen_joint_count}`;
    valEsr.textContent = patient.esr;
    valCrp.textContent = patient.crp;

    // Apply severity coloring to DAS28 box
    const das28Box = valDas28.parentElement;
    das28Box.className = 'metric-box'; // reset
    if (patient.das28 >= 5.1) {
        das28Box.classList.add('status-active'); // severe highlight
        valDas28.style.color = 'var(--danger)';
    } else if (patient.das28 >= 3.2) {
        das28Box.classList.add('status-active');
        valDas28.style.color = 'var(--warning)';
    } else {
        das28Box.classList.add('status-active');
        valDas28.style.color = 'var(--success)';
    }

    // Populate Subtype Assignment
    valSubtypeBadge.textContent = `Cluster ${clusterId}`;
    valSubtypeLabel.textContent = summary.subgroup_label;
    valCohortSize.textContent = `${summary.patient_count} patients`;
    valSerology.textContent = `RF: ${summary.rf_positive_percentage}%+ | Anti-CCP: ${summary.anti_ccp_positive_percentage}%+`;
    valMedication.textContent = summary.common_medication;

    // Populate Explainability rationale
    explanationContainer.innerHTML = '';
    const list = document.createElement('ul');
    explanation.explanation_bullets.forEach(bullet => {
        const li = document.createElement('li');
        li.textContent = bullet;
        list.appendChild(li);
    });
    explanationContainer.appendChild(list);

    // Redraw scatter plot highlighting the selected patient
    updateScatterPlot(patientId);
}

// Render feature importance bar chart
function renderFeatureImportance() {
    importanceContainer.innerHTML = '';
    
    // Grab top 8 driving features
    const topFeatures = dashboardData.feature_importance.slice(0, 8);
    const maxVal = Math.max(...topFeatures.map(f => f.importance));

    topFeatures.forEach(feat => {
        const item = document.createElement('div');
        item.className = 'importance-item';

        const pct = (feat.importance / maxVal) * 100;
        
        item.innerHTML = `
            <div class="importance-meta">
                <span>${formatFeatureName(feat.feature)}</span>
                <span>${(feat.importance * 100).toFixed(1)}%</span>
            </div>
            <div class="importance-bar-container">
                <div class="importance-bar-fill" style="width: 0%;"></div>
            </div>
        `;
        
        importanceContainer.appendChild(item);
        
        // Trigger fill animation
        setTimeout(() => {
            item.querySelector('.importance-bar-fill').style.width = `${pct}%`;
        }, 100);
    });
}

// Format raw column names to human readable strings
function formatFeatureName(name) {
    return name
        .replace(/_/g, ' ')
        .replace(/\b[a-z]/g, letter => letter.toUpperCase())
        .replace('Bmi', 'BMI')
        .replace('Esr', 'ESR')
        .replace('Crp', 'CRP')
        .replace('Das28', 'DAS28')
        .replace('Rf', 'RF')
        .replace('Prev', 'Prev.')
        .replace('Med', 'Med.');
}

// Draw/Update Chart.js scatter plot
function updateScatterPlot(highlightPatientId) {
    const coordsSource = activeProjection === 'umap' ? dashboardData.umap_coordinates : dashboardData.pca_coordinates;
    
    // Group coords by cluster
    const clusterGroups = {};
    let highlightedPoint = null;

    coordsSource.forEach(pt => {
        if (pt.patient_id === highlightPatientId) {
            highlightedPoint = pt;
        }
        
        if (!clusterGroups[pt.cluster]) {
            clusterGroups[pt.cluster] = [];
        }
        clusterGroups[pt.cluster].push({x: pt.x, y: pt.y});
    });

    // Define colors matching Chart palette
    const colors = {
        1: '#4F46E5', // Indigo
        2: '#10B981', // Emerald
        3: '#F59E0B', // Amber
        4: '#EC4899'  // Pink
    };

    const datasets = [];

    // Add dataset for each cluster cohort
    Object.keys(clusterGroups).forEach(cId => {
        datasets.push({
            label: `Subtype Cluster ${cId}`,
            data: clusterGroups[cId],
            backgroundColor: colors[cId] || '#64748B',
            borderColor: 'transparent',
            pointRadius: 4,
            pointHoverRadius: 6,
        });
    });

    // Add dataset for the highlighted patient
    if (highlightedPoint) {
        datasets.push({
            label: `Selected Patient (${highlightPatientId})`,
            data: [{x: highlightedPoint.x, y: highlightedPoint.y}],
            backgroundColor: '#FFFFFF',
            borderColor: '#EF4444',
            borderWidth: 3,
            pointRadius: 10,
            pointHoverRadius: 12,
            pointStyle: 'star',
            showLine: false
        });
    }

    if (chart) {
        chart.destroy();
    }

    const ctx = document.getElementById('projection-chart').getContext('2d');
    chart = new Chart(ctx, {
        type: 'scatter',
        data: { datasets },
        options: {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: {
                    position: 'bottom',
                    labels: {
                        color: '#94A3B8',
                        font: { family: 'Plus Jakarta Sans', size: 10 }
                    }
                },
                tooltip: {
                    callbacks: {
                        label: function(context) {
                            return `${context.dataset.label}: (${context.parsed.x.toFixed(2)}, ${context.parsed.y.toFixed(2)})`;
                        }
                    }
                }
            },
            scales: {
                x: {
                    grid: { color: 'rgba(255, 255, 255, 0.04)' },
                    ticks: { color: '#64748B' }
                },
                y: {
                    grid: { color: 'rgba(255, 255, 255, 0.04)' },
                    ticks: { color: '#64748B' }
                }
            }
        }
    });
}

// Initialise on load
window.addEventListener('DOMContentLoaded', () => {
    loadDashboardData();
});
