const form = document.getElementById('applicant-form');
const button = document.getElementById('predict-btn');
const buttonLabel = document.getElementById('button-label');
const score = document.getElementById('score');
const scoreBar = document.getElementById('score-bar');
const status = document.getElementById('risk-status');
const factorsContainer = document.getElementById('factors');
const shapBaseline = document.getElementById('shap-baseline');
const notice = document.getElementById('notice');

form.addEventListener('submit', async (event) => {
  event.preventDefault();
  if (!form.reportValidity()) return;

  button.disabled = true;
  buttonLabel.textContent = 'Assessing applicant…';
  status.className = 'risk-status';
  status.textContent = 'Running model and explanations…';
  factorsContainer.replaceChildren();
  const busy = document.createElement('p');
  busy.className = 'busy-text';
  busy.textContent = 'Calculating feature contributions…';
  factorsContainer.appendChild(busy);

  const payload = Object.fromEntries(new FormData(form).entries());
  try {
    const response = await fetch('/api/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || 'The assessment could not be completed.');

    const pct = Math.max(0, Math.min(100, result.probability * 100));
    score.textContent = pct.toFixed(1) + '%';
    scoreBar.style.width = pct.toFixed(2) + '%';
    scoreBar.className = 'bar-fill' + (result.higher_risk ? ' higher' : '');
    status.textContent = result.risk;
    status.className = 'risk-status ' + (result.higher_risk ? 'positive' : 'negative');
    const baselinePct = Number(result.shap_baseline) * 100;
    shapBaseline.textContent = Number.isFinite(baselinePct)
      ? `SHAP baseline: ${baselinePct.toFixed(1)}% default probability. Contributions show changes in percentage points; only the five strongest are listed.`
      : 'SHAP baseline could not be displayed.';
    factorsContainer.replaceChildren();
    result.factors.forEach((factor) => {
      const row = document.createElement('div');
      row.className = 'factor';
      const name = document.createElement('div');
      name.className = 'factor-name';
      // UK-facing wording only: preserve the original model feature and category values.
    name.textContent = factor.feature
      .replace(/^Existing credit lines$/i, 'Existing Credit')
      .replace(/^Checking Account Status:/i, 'Current account position:')
      .replace(/^Has Checking Account\b/i, 'Has a current account')
      .replace(/0 To 500 Gbp/gi, 'In credit (up to £500)')
      .replace(/500 Gbp Or More/gi, 'In credit (£500 or more)')
      .replace(/No Account/gi, 'No current account');
      const direction = document.createElement('span');
      direction.className = 'factor-direction ' + factor.direction;
      const percentagePoints = Number(factor.contribution) * 100;
      const directionLabel = factor.direction === 'higher' ? '↑ Higher risk' : '↓ Lower risk';
      const sign = percentagePoints >= 0 ? '+' : '−';
      direction.textContent = `${directionLabel} (${sign}${Math.abs(percentagePoints).toFixed(2)} pp)`;
      row.append(name, direction);
      factorsContainer.appendChild(row);
    });
    notice.textContent = result.notice;
  } catch (error) {
    status.textContent = 'Assessment unavailable';
    factorsContainer.replaceChildren();
    const message = document.createElement('div');
    message.className = 'error';
    message.textContent = error.message;
    factorsContainer.appendChild(message);
    notice.textContent = 'No applicant notice was generated.';
    score.textContent = '—';
    scoreBar.style.width = '0%';
    shapBaseline.textContent = 'No SHAP baseline available for this assessment.';
  } finally {
    button.disabled = false;
    buttonLabel.textContent = 'Generate risk assessment';
  }
});

// BEGIN CREDISCOPE APPLICANT NOTICE
/*
 * Applicant-friendly wording derived from the existing Python-generated
 * technical notice. This avoids changing Flask or crediscope.js.
 * The technical notice's reasons already come from notice_reasons(SHAP factors).
 */
document.addEventListener("DOMContentLoaded", function () {
  const technical = document.getElementById("notice");
  const applicant = document.getElementById("applicant-notice");
  if (!technical || !applicant) return;

  function updateApplicantNotice() {
    const source = technical.textContent.trim();
    const riskMatch = source.match(/assessed as\s+(higher|lower)\s+risk/i);

    // The backend has not yet returned an assessment (or has shown an error).
    if (!riskMatch) {
      applicant.textContent =
        "An applicant-friendly explanation will appear here once an assessment has been generated.";
      return;
    }

    const higherRisk = riskMatch[1].toLowerCase() === "higher";
    const opening = higherRisk
      ? "Based on the information you provided, there may be a higher chance of you having difficulty repaying this loan."
      : "Based on the information you provided, there appears to be a lower chance of you having difficulty repaying this loan.";

    // Reuse only the applicant-specific reasons actually supplied by Python.
    
    const reasonMatch = source.match(
        /(?:Your|The applicant['’]s)\s+(.+?)\s+(?:was|were)\s+the main factors? contributing to this (?:higher|lower)-risk assessment\./i
    );

    const singularReason =
        /(?:Your|The applicant['’]s)\s+.+?\s+was\s+the main factor contributing/i.test(source);

    const explanation = reasonMatch
      ? "Your " + reasonMatch[1] + (singularReason
          ? " was one of the main reasons for this."
          : " were some of the main reasons for this.")
      : "The information you provided was used to produce this assessment.";

    
    const closing =
      "This is not a final lending decision. " +
      "A member of our team will review your application. " +
      "If any information is incorrect, you can ask us to correct it. " +
      "You can request a human review or challenge this assessment.";


    applicant.textContent = opening + "\n\n" + explanation + "\n\n" + closing;
  }

  new MutationObserver(updateApplicantNotice).observe(technical, {
    childList: true,
    characterData: true,
    subtree: true
  });
  updateApplicantNotice();
});
// END CREDISCOPE APPLICANT NOTICE
