"""
A. Historical Pattern Detection

Matches column names against a catalogue of known patterns of historical
discrimination, then grades each match on whether the column is measurably
associated with a declared protected attribute.

Key capabilities:
- Flag columns NAMED like a known pattern (redlining, name-based screening,
  criminal-record screening and others). The name match is a prior
  (``prior_risk_level``), reported at LOW with ``evidence_kind="name_prior"``
  until an association is shown.
- Measure that association (bias-corrected Cramér's V, correlation ratio or
  absolute Pearson r) with a permutation p-value, Benjamini-Hochberg corrected
  over the pairs tested; only a measured association lets a finding keep its
  catalogue level.
- Screen a geographic column for outcome differences between areas, with
  small areas pooled and area rates shrunk.
- Look up documented precedent for a domain or an (attribute, domain) pair.
  Those are table lookups, not measurements.

Academic References:
    - Barocas, S. & Selbst, A.D. (2016). Big Data's Disparate Impact.
      California Law Review, 104(3), 671-732.
      https://doi.org/10.15779/Z38BG31

    - Eubanks, V. (2018). Automating Inequality: How High-Tech Tools Profile,
      Police, and Punish the Poor. St. Martin's Press.
      ISBN: 978-1250074317

    - Obermeyer, Z., Powers, B., Vogeli, C., & Mullainathan, S. (2019).
      Dissecting racial bias in an algorithm used to manage the health of populations.
      Science, 366(6464), 447-453.
      https://doi.org/10.1126/science.aax2342

    - Bertrand, M. & Mullainathan, S. (2004). Are Emily and Greg More Employable
      than Lakisha and Jamal? A Field Experiment on Labor Market Discrimination.
      American Economic Review, 94(4), 991-1013.
      https://doi.org/10.1257/0002828042002561

    - Rothstein, R. (2017). The Color of Law: A Forgotten History of How Our
      Government Segregated America. Liveright Publishing.
      ISBN: 978-1631492853

Official Data Sources & Databases:
    - HOLC Redlining Maps: University of Richmond's Mapping Inequality Project
      https://dsl.richmond.edu/panorama/redlining/

    - EEOC Guidelines on Criminal Records:
      https://www.eeoc.gov/laws/guidance/enforcement-guidance-consideration-arrest-and-conviction-records

    - FFIEC Home Mortgage Disclosure Act (HMDA) Data:
      https://ffiec.cfpb.gov/

    - US Census Bureau Demographic Data:
      https://data.census.gov/

    - CFPB Consumer Complaint Database:
      https://www.consumerfinance.gov/data-research/consumer-complaints/

    - HUD Fair Housing & Equal Opportunity:
      https://www.hud.gov/program_offices/fair_housing_equal_opp

    - CDC Social Vulnerability Index (SVI):
      https://www.atsdr.cdc.gov/placeandhealth/svi/

Note:
    The patterns in this module are based on academic research and documented
    historical practices. The package holds no geographic grade data; see the
    `geographic_data` module for what it does hold.
"""

import logging
import warnings
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from vfairness import _association as _assoc
from vfairness._json_boundary import _json_boundary
from vfairness._names import PROTECTED_ATTR_SYNONYMS, name_token_list, tokens_contain
from vfairness._not_assessed import NOT_ASSESSED


class HistoricalRiskLevel(Enum):
    """Risk levels for historical bias patterns."""

    CRITICAL = "critical"  # Direct encoding of historical discrimination
    HIGH = "high"  # Strong correlation with historical patterns
    MEDIUM = "medium"  # Moderate correlation, requires investigation
    LOW = "low"  # Weak signals, monitor
    NONE = "none"  # No detected historical pattern


@dataclass
class HistoricalPatternResult:
    """
    Result of historical pattern detection for a single feature.

    Attributes:
        feature: Column name analyzed
        risk_level: Assessed risk level for historical bias
        pattern_type: Type of historical pattern detected
        description: Human-readable description of the finding
        historical_context: Relevant historical context explaining the risk
        affected_groups: Groups potentially affected by this pattern
        confidence: Confidence score (0-1) in the detection
        recommendations: Suggested actions to address the risk
        evidence: Supporting evidence for the detection. May carry
            ``protected_correlations`` (attribute -> measured association in
            [0, 1]), ``protected_associations`` (attribute -> estimator, value,
            p-value and Benjamini-Hochberg q-value) and
            ``protected_correlations_not_assessable`` (attribute -> why no
            association could be taken); the last is never a 0.0 in the first.
        prior_risk_level: The catalogue level the name match carries. A prior,
            not a measurement.
        evidence_kind: ``"measured_association"`` when the column is
            measurably associated with a declared protected attribute (and
            ``risk_level`` then equals ``prior_risk_level``), or
            ``"name_prior"`` when only the name matched (``risk_level`` is then
            LOW: named like a known pattern, association not shown).
    """

    feature: str
    risk_level: HistoricalRiskLevel
    pattern_type: str
    description: str
    historical_context: str
    affected_groups: List[str]
    confidence: float
    recommendations: List[str]
    evidence: Dict[str, Any] = field(default_factory=dict)
    prior_risk_level: Optional[HistoricalRiskLevel] = None
    evidence_kind: str = "name_prior"

    @_json_boundary
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "feature": self.feature,
            "risk_level": self.risk_level.value,
            "prior_risk_level": (
                self.prior_risk_level.value if self.prior_risk_level is not None else None
            ),
            "evidence_kind": self.evidence_kind,
            "pattern_type": self.pattern_type,
            "description": self.description,
            "historical_context": self.historical_context,
            "affected_groups": self.affected_groups,
            "confidence": self.confidence,
            "recommendations": self.recommendations,
            "evidence": self.evidence,
        }


# HISTORICAL RISK PATTERNS CATALOG
# Comprehensive catalog of features and patterns linked to historical discrimination

HISTORICAL_RISK_PATTERNS: Dict[str, Dict[str, Any]] = {
    # GEOGRAPHIC DISCRIMINATION (Redlining, Segregation)
    "redlining_geographic": {
        "keywords": [
            "zip",
            "zipcode",
            "zip_code",
            "postal",
            "postcode",
            "postal_code",
            "neighborhood",
            "neighbourhood",
            "census_tract",
            "block_group",
            "census_block",
            "ward_code",
            "electoral_ward",
            "school_district",
            "district_code",
            "fips",
            "geoid",
            "tract",
            "block",
            "district",
            "ward",
        ],
        "pattern_type": "Geographic Redlining",
        "historical_context": (
            "Redlining was a discriminatory practice where banks and insurers "
            "refused services to residents of certain neighborhoods, predominantly "
            "those with Black and minority populations. The Home Owners' Loan "
            "Corporation (HOLC) maps from the 1930s-1940s created lasting segregation "
            "patterns that persist today. ZIP codes and census tracts often encode "
            "this historical discrimination."
        ),
        "affected_groups": ["Black/African American", "Hispanic/Latino", "Low-income"],
        "risk_level": HistoricalRiskLevel.HIGH,
        "recommendations": [
            "Evaluate if geographic feature is necessary for the model's purpose",
            "Test for disparate impact by cross-referencing with demographic data",
            "Consider using broader geographic aggregations to reduce discrimination risk",
            "Implement fairness constraints if geographic features must be used",
        ],
    },
    "neighborhood_names": {
        "keywords": [
            "area_name",
            "neighborhood_name",
            "district_name",
            "community",
            "locality",
            "suburb",
            "borough",
            "quarter",
        ],
        "pattern_type": "Neighborhood-based Discrimination",
        "historical_context": (
            "Neighborhood names can encode historical segregation patterns. "
            "Certain neighborhoods were designated for specific racial or ethnic "
            "groups through restrictive covenants, zoning laws, and informal practices. "
            "Names of historically segregated neighborhoods may trigger biased decisions."
        ),
        "affected_groups": ["Racial minorities", "Ethnic minorities", "Immigrants"],
        "risk_level": HistoricalRiskLevel.MEDIUM,
        "recommendations": [
            "Avoid using neighborhood names as direct features",
            "If needed, aggregate to larger geographic units",
            "Test for correlation with protected attributes",
        ],
    },
    # EDUCATIONAL DISCRIMINATION
    "educational_institution": {
        "keywords": [
            "school",
            "school_name",
            "university",
            "college",
            "alma_mater",
            "institution",
            "education_institution",
            "school_district",
            "school_code",
            "school_id",
        ],
        "pattern_type": "Educational Institutional Bias",
        "historical_context": (
            "Educational institutions have historically been segregated and unequally "
            "funded. School names and districts often reflect historical patterns of "
            "segregation and resource inequality. Using specific institution names can "
            "perpetuate advantages for historically privileged groups and disadvantages "
            "for those from underfunded schools."
        ),
        "affected_groups": ["Racial minorities", "Low-income", "First-generation students"],
        "risk_level": HistoricalRiskLevel.MEDIUM,
        "recommendations": [
            "Focus on skills and qualifications rather than institution names",
            "If using education features, use degree level rather than institution",
            "Consider blind review processes that remove institution names",
        ],
    },
    "legacy_admissions": {
        "keywords": [
            "legacy",
            "legacy_status",
            "parent_alumni",
            "family_connection",
            "donor",
            "donor_status",
            "development_case",
        ],
        "pattern_type": "Legacy Preference",
        "historical_context": (
            "Legacy preferences in education perpetuate historical advantages "
            "for families who could attend elite institutions when they excluded "
            "minorities. This creates a compounding advantage for historically "
            "privileged groups across generations."
        ),
        "affected_groups": ["First-generation students", "Racial minorities", "Low-income"],
        "risk_level": HistoricalRiskLevel.HIGH,
        "recommendations": [
            "Exclude legacy status from predictive models",
            "If used for analysis, control for socioeconomic status",
            "Consider its disparate impact on underrepresented groups",
        ],
    },
    # EMPLOYMENT DISCRIMINATION
    "employment_gaps": {
        "keywords": [
            "gap",
            "employment_gap",
            "career_gap",
            "resume_gap",
            "work_gap",
            "time_since_employment",
            "months_unemployed",
            "years_out",
        ],
        "pattern_type": "Employment Gap Penalty",
        "historical_context": (
            "Employment gaps disproportionately affect women (due to caregiving), "
            "individuals with disabilities or health conditions, formerly incarcerated "
            "individuals, and those affected by economic downturns that hit minority "
            "communities harder. Penalizing gaps perpetuates these historical inequities."
        ),
        "affected_groups": ["Women", "Caregivers", "Disabled individuals", "Formerly incarcerated"],
        "risk_level": HistoricalRiskLevel.MEDIUM,
        "recommendations": [
            "Evaluate skills and qualifications rather than continuous employment",
            "Allow candidates to explain gaps",
            "Consider the context of gaps (e.g., COVID-19, caregiving)",
        ],
    },
    "salary_history": {
        "keywords": [
            "salary_history",
            "previous_salary",
            "current_salary",
            "last_salary",
            "compensation_history",
            "pay_history",
            "prior_earnings",
        ],
        "pattern_type": "Salary History Perpetuation",
        "historical_context": (
            "Using salary history perpetuates the gender and racial wage gaps. "
            "Women and minorities have historically been paid less for the same work, "
            "and basing new offers on previous pay locks in this discrimination. "
            "Many jurisdictions have banned salary history inquiries for this reason."
        ),
        "affected_groups": ["Women", "Racial minorities", "Young workers"],
        "risk_level": HistoricalRiskLevel.HIGH,
        "recommendations": [
            "Do not use salary history in hiring or compensation decisions",
            "Base offers on the role's value and candidate qualifications",
            "Check if salary history bans apply in your jurisdiction",
        ],
    },
    # CRIMINAL JUSTICE DISCRIMINATION
    "criminal_records": {
        "keywords": [
            "arrest",
            "conviction",
            "criminal",
            "felony",
            "misdemeanor",
            "incarceration",
            "prison",
            "jail",
            "probation",
            "parole",
            "background_check",
            "criminal_history",
            "offense",
            "charge",
        ],
        "pattern_type": "Criminal Justice Bias",
        "historical_context": (
            "The criminal justice system has a well-documented history of racial "
            "bias in policing, prosecution, and sentencing. Black Americans are "
            "incarcerated at 5x the rate of white Americans. Using criminal records "
            "perpetuates this bias, as arrest records reflect policing patterns, "
            "not just criminal behavior."
        ),
        "affected_groups": ["Black/African American", "Hispanic/Latino", "Low-income"],
        "risk_level": HistoricalRiskLevel.CRITICAL,
        "recommendations": [
            "Distinguish between arrests and convictions (arrests reflect policing bias)",
            "Consider relevance of offense to the decision being made",
            "Apply individualized assessment rather than blanket exclusions",
            "Follow EEOC guidance on criminal record usage",
            "Recognize expunged records should not be used",
        ],
    },
    # HEALTHCARE DISCRIMINATION
    "healthcare_cost": {
        "keywords": [
            "healthcare_cost",
            "medical_cost",
            "health_expenditure",
            "claims_cost",
            "treatment_cost",
            "medical_spending",
            "healthcare_utilization",
            "health_spending",
        ],
        "pattern_type": "Healthcare Cost as Health Proxy",
        "historical_context": (
            "Obermeyer et al. (2019) demonstrated that using healthcare costs as a "
            "proxy for health needs systematically disadvantages Black patients. "
            "Due to historical barriers to healthcare access, Black patients incur "
            "lower costs at the same level of illness, leading algorithms to "
            "underestimate their health needs."
        ),
        "affected_groups": ["Black/African American", "Low-income", "Uninsured/Underinsured"],
        "risk_level": HistoricalRiskLevel.CRITICAL,
        "recommendations": [
            "Use direct health measures rather than cost as a proxy for health needs",
            "Audit algorithms for racial disparities in predictions",
            "Consider access barriers when interpreting healthcare data",
        ],
    },
    # FINANCIAL DISCRIMINATION
    "credit_history": {
        "keywords": [
            "credit_score",
            "credit_history",
            "fico",
            "credit_rating",
            "credit_report",
            "payment_history",
            "delinquency",
            "default_history",
            "bankruptcy",
        ],
        "pattern_type": "Credit History Bias",
        "historical_context": (
            "Credit scoring systems encode historical discrimination in lending. "
            "Redlining, predatory lending, and lack of access to mainstream banking "
            "have left minority communities with lower credit scores on average. "
            "Using credit scores can perpetuate these historical inequities."
        ),
        "affected_groups": [
            "Black/African American",
            "Hispanic/Latino",
            "Low-income",
            "Young adults",
        ],
        "risk_level": HistoricalRiskLevel.MEDIUM,
        "recommendations": [
            "Consider whether credit history is truly predictive for your use case",
            "Use alternative data sources that don't encode historical discrimination",
            "Test for disparate impact across demographic groups",
        ],
    },
    "banking_access": {
        "keywords": [
            "bank_account",
            "banking_status",
            "unbanked",
            "underbanked",
            "checking_account",
            "savings_account",
            "account_tenure",
        ],
        "pattern_type": "Banking Access Discrimination",
        "historical_context": (
            "Access to banking has historically been unequal. Minority and low-income "
            "communities are more likely to be unbanked or underbanked due to bank "
            "branch closures in their neighborhoods, discriminatory practices, and "
            "historical exclusion from the financial system."
        ),
        "affected_groups": ["Racial minorities", "Low-income", "Rural communities", "Immigrants"],
        "risk_level": HistoricalRiskLevel.MEDIUM,
        "recommendations": [
            "Avoid penalizing lack of traditional banking relationships",
            "Consider alternative financial behaviors as indicators",
            "Recognize that banking deserts affect certain communities disproportionately",
        ],
    },
    # NAME-BASED DISCRIMINATION
    "names": {
        "keywords": [
            "name",
            "first_name",
            "last_name",
            "surname",
            "given_name",
            "family_name",
            "full_name",
            "applicant_name",
            "candidate_name",
        ],
        "pattern_type": "Name-based Discrimination",
        "historical_context": (
            "Research shows significant discrimination based on names that signal "
            "race, ethnicity, gender, or religion. The Bertrand & Mullainathan (2004) "
            "study found that resumes with 'white-sounding' names received 50% more "
            "callbacks than identical resumes with 'Black-sounding' names."
        ),
        "affected_groups": [
            "Racial minorities",
            "Ethnic minorities",
            "Women",
            "Religious minorities",
        ],
        "risk_level": HistoricalRiskLevel.HIGH,
        "recommendations": [
            "Remove names from decision-making processes where possible",
            "Implement blind review for hiring and admissions",
            "Never use name-based predictions of demographic attributes",
        ],
    },
    # TECHNOLOGY ACCESS DISCRIMINATION
    "digital_access": {
        "keywords": [
            "device_type",
            "browser",
            "operating_system",
            "internet_speed",
            "connection_type",
            "mobile_vs_desktop",
            "app_version",
        ],
        "pattern_type": "Digital Divide",
        "historical_context": (
            "The digital divide reflects socioeconomic inequalities. Low-income and "
            "rural communities have less access to high-speed internet and modern "
            "devices. Using technology access signals can discriminate against "
            "these populations, creating a new form of digital redlining."
        ),
        "affected_groups": ["Low-income", "Rural communities", "Elderly", "Disabled individuals"],
        "risk_level": HistoricalRiskLevel.MEDIUM,
        "recommendations": [
            "Ensure services are accessible across device types and connection speeds",
            "Do not use device/browser signals for credit or risk decisions",
            "Test for disparate impact of technology requirements",
        ],
    },
    # EUROPEAN AI FAIRNESS PATTERNS
    # MIGRATION & NATIONALITY DISCRIMINATION (EU)
    "migration_background": {
        "keywords": [
            "nationality",
            "migration",
            "migrationshintergrund",
            "migration_background",
            "country_of_origin",
            "country_of_birth",
            "birth_country",
            "birthplace",
            "citizenship",
            "dual_nationality",
            "dual_citizenship",
            "residence_permit",
            "immigration_status",
            "visa_status",
            "refugee",
            "asylum",
            "migrant",
            "foreign_born",
            "native_born",
            "second_generation",
            "ethnic_origin",
        ],
        "pattern_type": "Migration Background Discrimination",
        "historical_context": (
            "In Europe, migration background (Migrationshintergrund in German) is a "
            "common proxy for ethnicity and race. The Dutch Childcare Benefits Scandal "
            "(Toeslagenaffaire, 2020) demonstrated how algorithms targeting families "
            "with dual nationality for fraud led to the wrongful persecution of 26,000 "
            "families and the resignation of the Dutch government. Nationality and "
            "country-of-birth features encode colonial histories, guest-worker programs "
            "(Gastarbeiter), and refugee patterns across Europe."
        ),
        "affected_groups": [
            "Immigrants",
            "Dual nationals",
            "Refugees",
            "Ethnic minorities",
            "Post-colonial communities",
        ],
        "risk_level": HistoricalRiskLevel.CRITICAL,
        "recommendations": [
            "Never use nationality or dual citizenship as fraud indicators",
            "Audit algorithms for disparate impact on migrant communities",
            "Comply with EU Race Equality Directive 2000/43/EC",
            "Consider that migration background correlates with socioeconomic disadvantage",
            "Reference: Dutch Toeslagenaffaire Parliamentary Inquiry (2020)",
        ],
    },
    # EUROPEAN WELFARE & BENEFITS ALGORITHMS
    "welfare_fraud_scoring": {
        "keywords": [
            "fraud_score",
            "fraud_risk",
            "fraud_probability",
            "risk_score",
            "risk_profile",
            "benefit_fraud",
            "welfare_fraud",
            "overpayment_risk",
            "compliance_score",
            "integrity_score",
            "toeslagen",
            "benefits",
            "social_welfare",
            "social_security",
            "unemployment_benefit",
            "housing_benefit",
            "child_benefit",
            "allowance",
        ],
        "pattern_type": "Welfare Fraud Algorithm Bias",
        "historical_context": (
            "European welfare fraud detection systems have shown systematic bias "
            "against ethnic minorities and low-income communities. The Dutch SyRI "
            "(System Risk Indication) was ruled a violation of ECHR Article 8 by "
            "The Hague District Court (2020, NJCM v. Netherlands). The system "
            "disproportionately targeted disadvantaged neighbourhoods. Similarly, "
            "the UK's Universal Credit algorithm and DWP fraud detection have been "
            "criticised for discriminatory profiling."
        ),
        "affected_groups": [
            "Ethnic minorities",
            "Low-income",
            "Single parents",
            "Disabled individuals",
            "Immigrants",
        ],
        "risk_level": HistoricalRiskLevel.CRITICAL,
        "recommendations": [
            "Audit fraud detection for disparate impact across protected groups",
            "Do not target specific neighbourhoods or demographics for enhanced scrutiny",
            "Ensure human oversight per EU AI Act requirements for high-risk systems",
            "Comply with ECHR Article 8 (right to private life) and GDPR Article 22",
            "Reference: The Hague District Court, SyRI ruling (2020)",
        ],
    },
    # EUROPEAN CREDIT & FINANCIAL SCORING
    "european_credit_scoring": {
        "keywords": [
            "schufa",
            "schufa_score",
            "kredit_score",
            "bonität",
            "bonitaet",
            "credit_bureau",
            "experian",
            "equifax",
            "creditreform",
            "postcode_score",
            "plz_score",
            "geo_score",
            "area_score",
            "neighbourhood_score",
            "neighborhood_score",
            "address_score",
        ],
        "pattern_type": "European Credit Scoring Bias",
        "historical_context": (
            "European credit scoring systems like SCHUFA (Germany), Experian (UK), "
            "and similar bureaus use opaque algorithms that can encode geographic and "
            "socioeconomic discrimination. The German Federal Court (BGH, 2024) ruled "
            "on SCHUFA transparency obligations. Postcode-based scoring "
            "(Postleitzahlen-Scoring) is the European equivalent of redlining, using "
            "neighbourhood demographics to assess individual creditworthiness. GDPR "
            "Article 22 gives individuals the right not to be subject to purely "
            "automated decisions with significant effects."
        ),
        "affected_groups": [
            "Immigrants",
            "Low-income",
            "Young adults",
            "Residents of disadvantaged areas",
        ],
        "risk_level": HistoricalRiskLevel.HIGH,
        "recommendations": [
            "Ensure credit scoring complies with GDPR Article 22 (automated decisions)",
            "Avoid postcode/PLZ-based scoring that proxies neighbourhood demographics",
            "Provide meaningful explanations of credit decisions per GDPR Article 15",
            "Test for disparate impact across ethnic and socioeconomic groups",
            "Reference: BGH SCHUFA ruling (2024); CJEU C-634/21 (2023)",
        ],
    },
    # EDUCATIONAL ALGORITHMS (EU)
    "exam_grading_algorithms": {
        "keywords": [
            "predicted_grade",
            "estimated_grade",
            "grade_prediction",
            "school_type",
            "school_category",
            "school_ranking",
            "school_performance",
            "centre_assessment",
            "teacher_assessment",
            "historical_results",
            "school_history",
            "school_deprivation",
            "free_school_meals",
            "fsm",
            "pupil_premium",
        ],
        "pattern_type": "Educational Grading Algorithm Bias",
        "historical_context": (
            "The 2020 UK A-Level/GCSE algorithm scandal (Ofqual) demonstrated how "
            "standardisation algorithms can systematically disadvantage students from "
            "state schools and deprived areas. The algorithm used school historical "
            "performance to moderate teacher-assessed grades, upgrading private school "
            "students while downgrading state school students, disproportionately "
            "affecting ethnic minority and low-income pupils. The policy was reversed "
            "after widespread protests."
        ),
        "affected_groups": [
            "Students from deprived areas",
            "Ethnic minority students",
            "State school students",
            "First-generation university applicants",
        ],
        "risk_level": HistoricalRiskLevel.CRITICAL,
        "recommendations": [
            "Do not use school-level historical performance to penalise individual students",
            "Audit grading algorithms for disparate impact by school type and demographics",
            "Ensure appeals processes are accessible to disadvantaged students",
            "Reference: Ofqual Review (2020); UK Education Select Committee Report",
        ],
    },
    # EMPLOYMENT ALGORITHMS (EU)
    "employment_profiling_eu": {
        "keywords": [
            "employability_score",
            "employability",
            "job_readiness",
            "ams_score",
            "labour_market_score",
            "reintegration_score",
            "jobseeker_profile",
            "activation_score",
            "workfare",
            "disability_status",
            "work_capacity",
            "reduced_capacity",
            "occupational_disability",
            "erwerbsminderung",
        ],
        "pattern_type": "Employment Profiling Algorithm Bias",
        "historical_context": (
            "The Austrian AMS (Arbeitsmarktservice) algorithm scored jobseekers to "
            "allocate training resources. Women received systematically lower scores "
            "due to statistical patterns of career interruptions (caregiving), and "
            "disabled individuals were scored lower due to perceived labour market "
            "barriers. The algorithm effectively denied resources to those who needed "
            "them most. The Austrian Data Protection Authority intervened, and "
            "AlgorithmWatch documented the case extensively."
        ),
        "affected_groups": [
            "Women",
            "Disabled individuals",
            "Older workers",
            "Long-term unemployed",
            "Migrants",
        ],
        "risk_level": HistoricalRiskLevel.HIGH,
        "recommendations": [
            "Do not use gender or disability as inputs to employment scoring",
            "Audit for indirect discrimination through correlated features",
            "Ensure human oversight for resource allocation decisions",
            "Comply with EU Employment Equality Directive 2000/78/EC",
            "Reference: Austrian DPA ruling on AMS; AlgorithmWatch (2019)",
        ],
    },
    # PREDICTIVE POLICING (EU)
    "predictive_policing_eu": {
        "keywords": [
            "crime_risk",
            "crime_score",
            "offender_score",
            "reoffending",
            "recidivism",
            "gang_score",
            "gangs_matrix",
            "hotspot",
            "crime_hotspot",
            "police_risk",
            "threat_score",
            "cas_score",
            "precobs",
            "predpol",
            "crime_prediction",
        ],
        "pattern_type": "Predictive Policing Bias",
        "historical_context": (
            "European predictive policing systems have been shown to encode and "
            "amplify ethnic profiling. The UK Metropolitan Police Gangs Matrix was "
            "found by Amnesty International (2018) to disproportionately target "
            "Black individuals: 78%% of entries were Black in a city where they "
            "are 13%% of the population. The Dutch CAS (Crime Anticipation System) "
            "and German PRECOBS have raised similar concerns. These systems create "
            "feedback loops: over-policed communities generate more crime data, "
            "leading to more policing."
        ),
        "affected_groups": [
            "Black communities",
            "Ethnic minorities",
            "Roma",
            "Young men",
            "Low-income neighbourhoods",
        ],
        "risk_level": HistoricalRiskLevel.CRITICAL,
        "recommendations": [
            "Audit for racial and ethnic disproportionality in risk scores",
            "Recognise that crime data reflects policing patterns, not just crime",
            "Ensure compliance with EU AI Act prohibition on social scoring",
            "Implement safeguards against feedback loops in crime prediction",
            "Reference: Amnesty International (2018); Dutch DPA ruling on CAS",
        ],
    },
    # ROMA & TRAVELLER DISCRIMINATION
    "roma_traveller_discrimination": {
        "keywords": [
            "roma",
            "traveller",
            "gypsy",
            "sinti",
            "nomad",
            "itinerant",
            "settled_status",
            "accommodation_type",
            "dwelling_type",
            "caravan",
            "halting_site",
            "encampment",
            "fixed_abode",
            "no_fixed_abode",
            "nfa",
        ],
        "pattern_type": "Roma and Traveller Discrimination",
        "historical_context": (
            "Roma and Traveller communities are Europe's most discriminated minority. "
            "The EU Fundamental Rights Agency (FRA) documents pervasive discrimination "
            "in housing, education, healthcare, and employment. Accommodation type "
            "and 'no fixed abode' features directly encode anti-Roma prejudice. "
            "Predictive systems in child protection and welfare have been shown to "
            "disproportionately flag Roma families. The Council of Europe's ECRI "
            "has issued multiple country reports on anti-Gypsyism in algorithmic systems."
        ),
        "affected_groups": ["Roma", "Sinti", "Travellers", "Nomadic communities"],
        "risk_level": HistoricalRiskLevel.CRITICAL,
        "recommendations": [
            "Never use accommodation type as a risk factor",
            "Audit child protection and welfare algorithms for anti-Roma bias",
            "Comply with EU Framework for Roma Equality (2020-2030)",
            "Ensure data collection does not stigmatise Roma communities",
            "Reference: FRA EU-MIDIS II (2016); Council of Europe ECRI reports",
        ],
    },
    # RELIGIOUS IDENTITY / APPEARANCE (EU)
    "religious_identity_eu": {
        "keywords": [
            "religion",
            "religious",
            "faith",
            "confession",
            "denomination",
            "headscarf",
            "hijab",
            "veil",
            "religious_symbol",
            "religious_dress",
            "church_tax",
            "kirchensteuer",
            "halal",
            "kosher",
            "religious_holiday",
            "sabbath",
            "prayer_time",
        ],
        "pattern_type": "Religious Identity Discrimination",
        "historical_context": (
            "Religious discrimination in Europe intersects with ethnic and migration "
            "discrimination, particularly for Muslim communities. CV studies across "
            "Europe show that applicants with Muslim-sounding names or headscarf photos "
            "receive significantly fewer callbacks. The ECHR has ruled on religious "
            "symbol cases (Dahlab v. Switzerland, 2001; Şahin v. Turkey, 2005). "
            "In Germany, the church tax (Kirchensteuer) field in employment data "
            "directly reveals religious affiliation. France's laïcité framework and "
            "Belgian headscarf bans create additional algorithmic risks."
        ),
        "affected_groups": [
            "Muslims",
            "Jewish communities",
            "Sikhs",
            "Religious minorities",
            "Women wearing religious dress",
        ],
        "risk_level": HistoricalRiskLevel.HIGH,
        "recommendations": [
            "Remove religious identifiers from decision-making features",
            "Audit name-based systems for anti-Muslim bias",
            "Do not use photo-based features that capture religious dress",
            "Comply with EU Charter of Fundamental Rights Article 21",
            "Reference: ECHR Dahlab (2001), Şahin (2005); EU Employment Directive",
        ],
    },
    # PLATFORM / GIG ECONOMY (EU)
    "platform_gig_scoring": {
        "keywords": [
            "rider_score",
            "driver_score",
            "worker_rating",
            "platform_rating",
            "customer_rating",
            "delivery_score",
            "performance_score",
            "gig_score",
            "freelancer_rating",
            "contractor_rating",
            "algorithmic_management",
            "task_allocation",
            "shift_allocation",
            "availability_score",
            "acceptance_rate",
            "cancellation_rate",
        ],
        "pattern_type": "Platform Work Algorithmic Bias",
        "historical_context": (
            "Algorithmic management in the gig economy has been shown to encode "
            "customer bias against ethnic minorities into worker ratings and task "
            "allocation. Italian courts ruled that Deliveroo's algorithm discriminated "
            "against workers who took time off for religious holidays or strikes. "
            "The EU Platform Workers Directive (2024) requires transparency in "
            "algorithmic management. Research shows that customer ratings reflect "
            "racial bias (lower ratings for non-white workers), which then affects "
            "job allocation, creating a discrimination feedback loop."
        ),
        "affected_groups": [
            "Ethnic minority workers",
            "Migrant workers",
            "Religious minorities",
            "Workers with disabilities",
        ],
        "risk_level": HistoricalRiskLevel.HIGH,
        "recommendations": [
            "Audit customer ratings for racial and ethnic bias before using in algorithms",
            "Do not penalise workers for religious holiday absences",
            "Comply with EU Platform Workers Directive transparency requirements",
            "Implement human review for deactivation and task allocation decisions",
            "Reference: Bologna Tribunal Deliveroo ruling (2021); EU Directive 2024/2831",
        ],
    },
    # BIOMETRIC & FACIAL RECOGNITION (EU)
    "biometric_identification": {
        "keywords": [
            "biometric",
            "facial_recognition",
            "face_id",
            "face_match",
            "face_score",
            "biometric_score",
            "fingerprint",
            "iris",
            "iris_scan",
            "iris_code",
            "iris_template",
            "liveness_score",
            "identity_verification",
            "kyc_score",
            "emotion_recognition",
            "sentiment_score",
            "facial_analysis",
            "age_estimation",
            "gender_detection",
        ],
        "pattern_type": "Biometric Identification Bias",
        "historical_context": (
            "Facial recognition and biometric systems have documented accuracy "
            "disparities across skin tones, gender, and age. Research by Buolamwini & "
            "Gebru (2018, Gender Shades) found error rates up to 34.7%% higher for "
            "dark-skinned women. The EU AI Act (2024) prohibits real-time remote "
            "biometric identification in public spaces (with limited exceptions) and "
            "classifies biometric categorisation as high-risk. Emotion recognition "
            "systems are banned in workplaces and education under the Act."
        ),
        "affected_groups": [
            "Dark-skinned individuals",
            "Women",
            "Elderly",
            "Trans and non-binary individuals",
            "People with disabilities",
        ],
        "risk_level": HistoricalRiskLevel.CRITICAL,
        "recommendations": [
            "Test biometric systems for accuracy disparities across demographics",
            "Comply with EU AI Act restrictions on biometric identification",
            "Never use emotion recognition in employment or education contexts",
            "Provide non-biometric alternatives for identity verification",
            "Reference: Buolamwini & Gebru (2018); EU AI Act (2024) Art. 5, Annex III",
        ],
    },
    # SOCIAL HOUSING & ACCOMMODATION (EU)
    "social_housing_eu": {
        "keywords": [
            "council_housing",
            "social_housing",
            "housing_allocation",
            "housing_priority",
            "housing_band",
            "waiting_list",
            "hlm",
            "sozialwohnung",
            "wohnungsvergabe",
            "housing_register",
            "homeless",
            "homelessness",
            "rough_sleeping",
            "temporary_accommodation",
            "housing_benefit",
            "wohngeld",
            "apl",
            "housing_association",
        ],
        "pattern_type": "Social Housing Algorithm Bias",
        "historical_context": (
            "Social housing allocation algorithms across Europe have been shown to "
            "encode neighbourhood segregation patterns. UK council housing allocation "
            "systems (choice-based lettings) can disadvantage non-English speakers "
            "and digitally excluded groups. French HLM (habitation à loyer modéré) "
            "allocation has been criticised for perpetuating ethnic segregation. "
            "Homelessness prediction models risk encoding systemic factors "
            "(racism, immigration status) as individual risk factors."
        ),
        "affected_groups": [
            "Ethnic minorities",
            "Immigrants",
            "Roma",
            "Large families",
            "Single parents",
            "Disabled individuals",
        ],
        "risk_level": HistoricalRiskLevel.HIGH,
        "recommendations": [
            "Audit housing allocation for disparate impact by ethnicity and nationality",
            "Ensure digital allocation systems are accessible in multiple languages",
            "Do not use neighbourhood-level deprivation to deny housing in that area",
            "Comply with EU Race Equality Directive in housing provision",
            "Reference: UK Shelter reports; French Défenseur des droits; FEANTSA",
        ],
    },
    # LANGUAGE & ACCENT DISCRIMINATION (EU)
    "language_discrimination": {
        "keywords": [
            "language",
            "native_language",
            "mother_tongue",
            "language_proficiency",
            "accent",
            "dialect",
            "language_test",
            "language_score",
            "multilingual",
            "monolingual",
            "interpreter",
            "translation",
            "language_barrier",
            "communication_score",
            "fluency",
            "minority_language",
            "regional_language",
        ],
        "pattern_type": "Language and Accent Discrimination",
        "historical_context": (
            "NLP and voice-based systems show bias against non-native speakers, "
            "regional dialects, and minority languages. Speech recognition accuracy "
            "drops significantly for accented speech, and automated interview systems "
            "can penalise non-native speakers. Europe's linguistic diversity (with "
            "minority languages like Welsh, Basque, Catalan, Romani, Sámi, and many "
            "others) means language-based features can proxy for ethnicity, "
            "nationality, and social class. The European Charter for Regional or "
            "Minority Languages protects linguistic diversity."
        ),
        "affected_groups": [
            "Non-native speakers",
            "Immigrants",
            "Regional minorities",
            "Deaf individuals",
            "Working class",
        ],
        "risk_level": HistoricalRiskLevel.MEDIUM,
        "recommendations": [
            "Test NLP/voice systems for accuracy across accents and dialects",
            "Do not use language proficiency as a proxy for competence in unrelated tasks",
            "Provide multilingual access to algorithmic decision systems",
            "Comply with European Charter for Regional or Minority Languages",
            "Reference: EU Charter Art. 21-22; Council of Europe language rights",
        ],
    },
    # EU AI ACT: PROHIBITED & HIGH-RISK PATTERNS (Regulation 2024/1689)
    # SOCIAL SCORING: PROHIBITED (Art. 5(1)(c))
    "euaia_social_scoring": {
        "keywords": [
            "social_score",
            "social_credit",
            "citizen_score",
            "civic_score",
            "trustworthiness_score",
            "reliability_score",
            "social_rating",
            "behaviour_score",
            "behavioral_score",
            "social_trustworthiness",
            "social_ranking",
            "citizen_ranking",
            "loyalty_score",
            "community_score",
            "societal_score",
            "social_compliance",
        ],
        "pattern_type": "Social Scoring: PROHIBITED under EU AI Act Art. 5(1)(c)",
        "historical_context": (
            "The EU AI Act (Regulation 2024/1689) Art. 5(1)(c) explicitly prohibits "
            "AI systems that evaluate or classify individuals based on their social "
            "behaviour or personal characteristics, where the resulting social score "
            "leads to detrimental or unfavourable treatment unrelated to the context "
            "in which the data was generated, or disproportionate to the social "
            "behaviour. This prohibition directly addresses China-style social credit "
            "systems but also covers any algorithmic social scoring that aggregates "
            "behavioural signals to rank individuals. The prohibition applies to both "
            "public authorities and private entities operating within the EU."
        ),
        "affected_groups": [
            "All individuals",
            "Ethnic minorities",
            "Low-income",
            "Politically active individuals",
            "Religious minorities",
        ],
        "risk_level": HistoricalRiskLevel.CRITICAL,
        "recommendations": [
            "PROHIBITED: Remove any social scoring features (EU AI Act Art. 5(1)(c))",
            "Do not aggregate behavioural signals into general trustworthiness scores",
            "Ensure compliance: penalties up to €35 million or 7% of global turnover",
            "Audit existing scoring systems for social scoring characteristics",
            "Reference: EU AI Act Art. 5(1)(c); Recitals 31-32",
        ],
    },
    # EMOTION RECOGNITION: PROHIBITED in workplace/education (Art. 5(1)(f))
    "euaia_emotion_recognition": {
        "keywords": [
            "emotion_recognition",
            "emotion_detection",
            "emotion_score",
            "sentiment_analysis",
            "affect_recognition",
            "mood_detection",
            "facial_emotion",
            "voice_emotion",
            "stress_detection",
            "engagement_score",
            "attention_score",
            "fatigue_detection",
            "drowsiness_detection",
            "micro_expression",
            "emotional_state",
            "valence_arousal",
            "affective_computing",
            "emotion_ai",
        ],
        "pattern_type": "Emotion Recognition: PROHIBITED in workplace/education (Art. 5(1)(f))",
        "historical_context": (
            "The EU AI Act Art. 5(1)(f) prohibits AI systems that infer emotions "
            "of individuals in the workplace and educational institutions, except "
            "where intended for medical or safety purposes (e.g., driver drowsiness "
            "in safety-critical transport). The scientific basis for emotion "
            "recognition is contested: a 2019 meta-review by Barrett et al. in "
            "Psychological Science in the Public Interest found that facial "
            "expressions are not reliable indicators of emotional states. Systems "
            "show significant accuracy disparities by race and gender (Buolamwini "
            "& Gebru, 2018). The prohibition reflects both scientific uncertainty "
            "and the fundamental rights risks of workplace surveillance."
        ),
        "affected_groups": [
            "Workers",
            "Students",
            "Dark-skinned individuals",
            "Women",
            "Neurodiverse individuals",
            "People with disabilities",
        ],
        "risk_level": HistoricalRiskLevel.CRITICAL,
        "recommendations": [
            "PROHIBITED in workplace and education: Remove emotion recognition features",
            "Only medical/safety exceptions apply (e.g., driver alertness monitoring)",
            "Do not use engagement or attention scores derived from facial/voice analysis",
            "Penalties: up to €35 million or 7% of global turnover",
            "Reference: EU AI Act Art. 5(1)(f); Barrett et al. (2019) PSiPI",
        ],
    },
    # BIOMETRIC CATEGORISATION by sensitive attributes: PROHIBITED (Art. 5(1)(g))
    "euaia_biometric_categorisation": {
        "keywords": [
            "biometric_category",
            "biometric_classification",
            "race_detection",
            "ethnicity_detection",
            "religion_detection",
            "sexual_orientation_detection",
            "political_opinion_detection",
            "skin_tone",
            "skin_color",
            "skin_colour",
            "race_prediction",
            "ethnicity_prediction",
            "gender_classification",
            "age_classification",
            "biometric_profiling",
            "facial_classification",
            "physiognomy",
            "phrenology",
        ],
        "pattern_type": "Biometric Categorisation: PROHIBITED (Art. 5(1)(g))",
        "historical_context": (
            "The EU AI Act Art. 5(1)(g) prohibits biometric categorisation systems "
            "that infer sensitive attributes including race, political opinions, trade "
            "union membership, religious beliefs, sex life, or sexual orientation. "
            "Exceptions exist only for labelling/filtering lawfully acquired biometric "
            "datasets and law enforcement categorisation. This prohibition addresses "
            "the pseudoscientific use of physiognomic features to predict behaviour "
            "or identity, which echoes discredited 19th-century practices. Research "
            "(Buolamwini & Gebru, 2018; Raji & Buolamwini, 2019) demonstrated "
            "systematic racial and gender bias in facial analysis systems."
        ),
        "affected_groups": [
            "Racial minorities",
            "Ethnic minorities",
            "Religious minorities",
            "LGBTQ+ individuals",
            "Political activists",
        ],
        "risk_level": HistoricalRiskLevel.CRITICAL,
        "recommendations": [
            "PROHIBITED: Do not categorise individuals by sensitive attributes via biometrics",
            "Remove any race, ethnicity, or religion prediction features",
            "Exception only for lawful dataset labelling, not for individual decisions",
            "Penalties: up to €35 million or 7% of global turnover",
            "Reference: EU AI Act Art. 5(1)(g); Recital 44",
        ],
    },
    # SUBLIMINAL / MANIPULATIVE AI: PROHIBITED (Art. 5(1)(a))
    "euaia_manipulative_ai": {
        "keywords": [
            "dark_pattern",
            "dark_patterns",
            "nudge_score",
            "nudging",
            "subliminal",
            "manipulation_score",
            "persuasion_score",
            "addiction_score",
            "engagement_maximisation",
            "engagement_optimization",
            "attention_capture",
            "compulsive_usage",
            "retention_score",
            "behavioural_nudge",
            "behavioral_nudge",
            "choice_architecture",
            "deceptive_design",
            "addictive_design",
        ],
        "pattern_type": "Manipulative/Subliminal AI: PROHIBITED (Art. 5(1)(a))",
        "historical_context": (
            "The EU AI Act Art. 5(1)(a) prohibits AI systems deploying subliminal, "
            "manipulative, or deceptive techniques to materially distort behaviour "
            "in a manner that causes or is reasonably likely to cause significant harm. "
            "This covers dark patterns, addictive design, and AI-driven behavioural "
            "manipulation. Research by the European Commission's Joint Research Centre "
            "(JRC) and the OECD has documented how algorithmic choice architecture can "
            "exploit cognitive biases. The prohibition also covers AI systems that "
            "exploit vulnerabilities related to age, disability, or socio-economic "
            "circumstances (Art. 5(1)(b))."
        ),
        "affected_groups": [
            "Minors",
            "Elderly",
            "Persons with disabilities",
            "Low digital literacy individuals",
            "Economically vulnerable",
        ],
        "risk_level": HistoricalRiskLevel.CRITICAL,
        "recommendations": [
            "PROHIBITED: Do not deploy subliminal or manipulative AI techniques",
            "Audit recommendation systems for manipulative engagement patterns",
            "Special protection required for vulnerable groups (minors, elderly, disabled)",
            "Penalties: up to €35 million or 7% of global turnover",
            "Reference: EU AI Act Art. 5(1)(a-b); Recitals 29-30",
        ],
    },
    # HIGH-RISK: RECRUITMENT & EMPLOYMENT (Annex III, area 4)
    "euaia_hr_recruitment": {
        "keywords": [
            "cv_score",
            "resume_score",
            "candidate_score",
            "candidate_ranking",
            "hiring_score",
            "recruitment_score",
            "interview_score",
            "applicant_ranking",
            "job_match_score",
            "talent_score",
            "screening_score",
            "shortlist_score",
            "fitment_score",
            "promotion_score",
            "termination_score",
            "performance_rating",
            "performance_review",
            "task_allocation_score",
            "workforce_analytics",
        ],
        "pattern_type": "High-Risk: Employment & Recruitment (Annex III, area 4)",
        "historical_context": (
            "The EU AI Act classifies AI systems used in recruitment, candidate "
            "evaluation, promotion, termination, task allocation based on personality "
            "traits, and performance monitoring as HIGH-RISK (Annex III, area 4). "
            "Providers must implement risk management, data governance, human oversight, "
            "and bias testing. Amazon's discontinued AI hiring tool (2018) demonstrated "
            "how training data can encode gender bias: it systematically downgraded "
            "women's CVs. The Austrian AMS algorithm (2019) similarly discriminated "
            "against women and disabled jobseekers. These systems require conformity "
            "assessment and registration in the EU database before deployment."
        ),
        "affected_groups": [
            "Women",
            "Ethnic minorities",
            "Older workers",
            "Persons with disabilities",
            "Career gap individuals",
        ],
        "risk_level": HistoricalRiskLevel.HIGH,
        "recommendations": [
            "HIGH-RISK under EU AI Act: Implement full conformity assessment",
            "Conduct bias testing across gender, ethnicity, age, disability before deployment",
            "Ensure human oversight: no fully automated hiring/termination decisions",
            "Register system in EU database; maintain technical documentation",
            "Reference: EU AI Act Annex III area 4; Art. 9-15",
        ],
    },
    # HIGH-RISK: CREDITWORTHINESS ASSESSMENT (Annex III, area 5(b))
    "euaia_creditworthiness": {
        "keywords": [
            "credit_decision",
            "creditworthiness",
            "credit_assessment",
            "loan_decision",
            "lending_decision",
            "credit_approval",
            "loan_approval",
            "mortgage_decision",
            "underwriting_decision",
            "credit_limit_decision",
            "default_prediction",
            "default_probability",
            "pd_score",
            "probability_of_default",
            "credit_risk_score",
            "affordability_score",
            "repayment_probability",
        ],
        "pattern_type": "High-Risk: Creditworthiness Assessment (Annex III, area 5(b))",
        "historical_context": (
            "The EU AI Act classifies AI systems evaluating creditworthiness or "
            "credit scoring as HIGH-RISK (Annex III, area 5(b)), except for systems "
            "designed to detect financial fraud. This reflects decades of documented "
            "discrimination in lending, from US redlining (Rothstein, 2017) to "
            "European postcode scoring (SCHUFA/BGH ruling, 2024). The CJEU ruling "
            "in Case C-634/21 (SCHUFA, 2023) clarified that automated credit scoring "
            "falls under GDPR Art. 22. Combined with the AI Act, credit scoring AI "
            "must implement risk management, data governance, transparency, and human "
            "oversight. The European Banking Authority (EBA) has issued guidelines "
            "on AI in credit risk assessment."
        ),
        "affected_groups": [
            "Ethnic minorities",
            "Immigrants",
            "Low-income individuals",
            "Young adults",
            "Women",
            "Residents of disadvantaged areas",
        ],
        "risk_level": HistoricalRiskLevel.HIGH,
        "recommendations": [
            "HIGH-RISK under EU AI Act: Full conformity assessment required",
            "Test for disparate impact across ethnicity, gender, age, geography",
            "Provide meaningful explanations per GDPR Art. 22 + AI Act Art. 13",
            "Do not use postcode/neighbourhood scoring as sole credit factor",
            "Reference: EU AI Act Annex III area 5(b); CJEU C-634/21; EBA guidelines",
        ],
    },
    # HIGH-RISK: EDUCATION ACCESS & ASSESSMENT (Annex III, area 3)
    "euaia_education": {
        "keywords": [
            "admission_score",
            "admission_decision",
            "enrollment_decision",
            "student_assessment",
            "automated_grading",
            "ai_grading",
            "learning_analytics",
            "student_risk",
            "dropout_prediction",
            "dropout_risk",
            "student_profiling",
            "academic_risk",
            "plagiarism_score",
            "cheating_detection",
            "proctoring_score",
            "exam_monitoring",
            "student_monitoring",
            "learning_path",
        ],
        "pattern_type": "High-Risk: Education & Training (Annex III, area 3)",
        "historical_context": (
            "The EU AI Act classifies AI systems determining access to or admission "
            "to educational institutions, evaluating learning outcomes, assessing "
            "appropriate education levels, and monitoring prohibited student behaviour "
            "during tests as HIGH-RISK (Annex III, area 3). The 2020 UK A-Level scandal "
            "(Ofqual) is the defining cautionary tale: an algorithm used school-level "
            "historical performance to moderate grades, systematically disadvantaging "
            "state school and ethnic minority students. Automated proctoring systems "
            "have shown racial bias (darker skin tones flagged more frequently). "
            "Learning analytics and dropout prediction models risk encoding "
            "socioeconomic disadvantage as individual deficiency."
        ),
        "affected_groups": [
            "Students from deprived areas",
            "Ethnic minority students",
            "Students with disabilities",
            "First-generation students",
            "Non-native language speakers",
        ],
        "risk_level": HistoricalRiskLevel.HIGH,
        "recommendations": [
            "HIGH-RISK under EU AI Act: Implement conformity assessment procedures",
            "Test proctoring and monitoring systems for racial and disability bias",
            "Do not use school-level performance to penalise individual students",
            "Ensure human review of all automated admission and grading decisions",
            "Reference: EU AI Act Annex III area 3; Ofqual Review (2020)",
        ],
    },
    # HIGH-RISK: ESSENTIAL SERVICES, benefits and insurance (Annex III, area 5(a))
    "euaia_essential_services": {
        "keywords": [
            "benefit_eligibility",
            "benefits_assessment",
            "welfare_eligibility",
            "service_eligibility",
            "entitlement_score",
            "eligibility_score",
            "insurance_risk",
            "insurance_pricing",
            "insurance_score",
            "health_insurance_risk",
            "life_insurance_risk",
            "actuarial_score",
            "risk_premium",
            "claims_prediction",
            "emergency_triage",
            "emergency_priority",
            "dispatch_priority",
            "triage_score",
        ],
        "pattern_type": "High-Risk: Essential Services & Insurance (Annex III, area 5(a))",
        "historical_context": (
            "The EU AI Act classifies AI systems used by public authorities to "
            "evaluate eligibility for public benefits and services (including "
            "allocation, reduction, revocation, or recovery), evaluate "
            "creditworthiness, and assess risk/pricing in health and life insurance "
            "as HIGH-RISK (Annex III, area 5). This reflects documented discrimination "
            "in welfare algorithms (Dutch Toeslagenaffaire, UK Universal Credit) and "
            "insurance pricing (gender-based pricing banned by CJEU Test-Achats ruling "
            "C-236/09, 2011). Emergency triage and dispatch AI is also high-risk, "
            "requiring conformity assessment to prevent discriminatory prioritisation."
        ),
        "affected_groups": [
            "Low-income individuals",
            "Ethnic minorities",
            "Immigrants",
            "Persons with disabilities",
            "Elderly",
            "Single parents",
        ],
        "risk_level": HistoricalRiskLevel.HIGH,
        "recommendations": [
            "HIGH-RISK under EU AI Act: Full conformity assessment required",
            "Audit benefit eligibility algorithms for ethnic and socioeconomic bias",
            "Do not use protected attributes for insurance risk pricing",
            "Ensure human oversight for benefit allocation and revocation decisions",
            "Reference: EU AI Act Annex III area 5; CJEU Test-Achats (2011)",
        ],
    },
    # HIGH-RISK: LAW ENFORCEMENT (Annex III, area 6)
    "euaia_law_enforcement": {
        "keywords": [
            "risk_assessment_le",
            "reoffending_risk",
            "recidivism_risk",
            "crime_risk_score",
            "threat_assessment",
            "dangerousness_score",
            "polygraph",
            "lie_detection",
            "deception_detection",
            "evidence_reliability",
            "criminal_profiling",
            "suspect_profiling",
            "victimisation_risk",
            "victim_risk",
            "offender_risk",
        ],
        "pattern_type": "High-Risk: Law Enforcement (Annex III, area 6)",
        "historical_context": (
            "The EU AI Act classifies AI systems used in law enforcement for "
            "individual risk assessment, polygraph/lie detection, evidence reliability "
            "evaluation, crime victim risk assessment, and criminal profiling as "
            "HIGH-RISK (Annex III, area 6). Note: purely profile-based crime "
            "prediction without objective facts is PROHIBITED under Art. 5(1)(d). "
            "The COMPAS recidivism algorithm (US) was shown to have double the false "
            "positive rate for Black defendants (ProPublica, 2016). UK Gangs Matrix "
            "and Dutch CAS show similar European biases. The AI Act requires "
            "fundamental rights impact assessments for law enforcement AI."
        ),
        "affected_groups": [
            "Ethnic minorities",
            "Black communities",
            "Roma",
            "Young men",
            "Low-income neighbourhoods",
            "Immigrants",
        ],
        "risk_level": HistoricalRiskLevel.HIGH,
        "recommendations": [
            "HIGH-RISK under EU AI Act: Conformity assessment + FRIA required",
            "Purely profile-based crime prediction is PROHIBITED (Art. 5(1)(d))",
            "Audit risk scores for racial and ethnic disproportionality",
            "Conduct fundamental rights impact assessment before deployment",
            "Reference: EU AI Act Annex III area 6; Art. 5(1)(d); Art. 27",
        ],
    },
    # HIGH-RISK: MIGRATION & BORDER CONTROL (Annex III, area 7)
    "euaia_migration_border": {
        "keywords": [
            "asylum_assessment",
            "asylum_score",
            "visa_decision",
            "visa_risk",
            "border_risk",
            "immigration_risk",
            "travel_risk",
            "irregular_migration",
            "migration_risk",
            "residence_permit_decision",
            "deportation_risk",
            "return_decision",
            "health_risk_migration",
            "security_risk_migration",
            "document_verification",
            "travel_document",
            "etias",
        ],
        "pattern_type": "High-Risk: Migration & Border Control (Annex III, area 7)",
        "historical_context": (
            "The EU AI Act classifies AI systems used for asylum application "
            "examination, visa and residence permit decisions, polygraphs at borders, "
            "irregular migration risk assessment, and health/security risk screening "
            "as HIGH-RISK (Annex III, area 7). The EU's ETIAS (European Travel "
            "Information and Authorisation System) and the Entry-Exit System raise "
            "significant profiling concerns. Frontex's risk analysis algorithms have "
            "been criticised by the EU Ombudsman and FRA for potential ethnic profiling. "
            "The Act specifically requires that these systems do not discriminate based "
            "on nationality, ethnicity, or religion."
        ),
        "affected_groups": [
            "Asylum seekers",
            "Refugees",
            "Visa applicants",
            "Third-country nationals",
            "Muslim-majority country nationals",
            "African nationals",
        ],
        "risk_level": HistoricalRiskLevel.HIGH,
        "recommendations": [
            "HIGH-RISK under EU AI Act: Full conformity assessment required",
            "Must not discriminate based on nationality, ethnicity, or religion",
            "Conduct fundamental rights impact assessment (Art. 27)",
            "Ensure human review for all asylum and visa decisions",
            "Reference: EU AI Act Annex III area 7; FRA reports; EU Ombudsman",
        ],
    },
    # HIGH-RISK: JUDICIAL / DEMOCRATIC PROCESSES (Annex III, area 8)
    "euaia_justice_democracy": {
        "keywords": [
            "sentencing_score",
            "judicial_prediction",
            "case_prediction",
            "legal_outcome_prediction",
            "recidivism_prediction",
            "bail_score",
            "pretrial_risk",
            "dispute_resolution_score",
            "adr_score",
            "election_influence",
            "voter_targeting",
            "political_profiling",
            "voter_score",
            "political_ad_targeting",
            "campaign_targeting",
            "disinformation_score",
        ],
        "pattern_type": "High-Risk: Justice & Democratic Processes (Annex III, area 8)",
        "historical_context": (
            "The EU AI Act classifies AI systems used for researching and interpreting "
            "facts and applying law, alternative dispute resolution, and influencing "
            "elections or voting behaviour as HIGH-RISK (Annex III, area 8). This "
            "reflects concerns about algorithmic justice (France banned predictive "
            "analytics of judicial decisions in 2019) and election manipulation "
            "(Cambridge Analytica scandal, 2018). The prohibition on election "
            "influence excludes tools that do not directly interact with individuals "
            "(e.g., campaign logistics). AI-assisted judicial decisions must maintain "
            "judicial independence and ensure the right to a fair trial (ECHR Art. 6)."
        ),
        "affected_groups": [
            "Defendants",
            "Litigants",
            "Voters",
            "Political minorities",
            "Marginalised communities",
        ],
        "risk_level": HistoricalRiskLevel.HIGH,
        "recommendations": [
            "HIGH-RISK under EU AI Act: Conformity assessment required",
            "Judicial AI must preserve judicial independence and fair trial rights",
            "Election-related AI targeting is high-risk; manipulation is prohibited",
            "French precedent: predictive analytics of judicial decisions banned (2019)",
            "Reference: EU AI Act Annex III area 8; ECHR Art. 6; Art. 5(1)(a)",
        ],
    },
    # SWISS-SPECIFIC AI FAIRNESS PATTERNS
    # RESIDENCE PERMIT SYSTEM (CH)
    "swiss_permit_system": {
        "keywords": [
            "aufenthaltsbewilligung",
            "permit_type",
            "permit_status",
            "residence_permit",
            "bewilligung",
            "ausweis",
            "ausweis_b",
            "ausweis_c",
            "ausweis_l",
            "ausweis_f",
            "ausweis_n",
            "ausweis_s",
            "niederlassung",
            "niederlassungsbewilligung",
            "grenzgänger",
            "grenzgaenger",
            "frontalier",
            "aufenthalt",
            "kurzaufenthalt",
            "vorläufig_aufgenommen",
            "vorlaeufig_aufgenommen",
        ],
        "pattern_type": "Swiss Residence Permit Discrimination",
        "historical_context": (
            "Switzerland's tiered permit system (B=temporary, C=permanent, "
            "L=short-term, F=provisionally admitted, N=asylum seeker, S=protection "
            "status) creates a legal hierarchy that strongly correlates with nationality "
            "and ethnicity. Permit type affects access to housing, credit, employment, "
            "and insurance. Studies by the Swiss Forum for Migration (SFM) show that "
            "permit status is used as a proxy for integration and trustworthiness, "
            "systematically disadvantaging non-EU nationals, refugees, and provisionally "
            "admitted persons. Using permit type in algorithms perpetuates a system where "
            "legal status becomes a proxy for national origin."
        ),
        "affected_groups": [
            "Non-EU nationals",
            "Refugees",
            "Provisionally admitted persons",
            "Asylum seekers",
            "Third-country nationals",
        ],
        "risk_level": HistoricalRiskLevel.CRITICAL,
        "recommendations": [
            "Do not use permit type as a feature in credit, housing, or employment algorithms",
            "Audit whether permit status proxies for nationality or ethnicity",
            "Comply with Swiss Federal Act on Foreign Nationals (AIG/LEI) anti-discrimination provisions",
            "Consider that permit status reflects immigration policy, not individual risk",
            "Reference: SFM/Uni Neuchâtel studies; Federal Commission against Racism (EKR/CFR)",
        ],
    },
    # BETREIBUNGSREGISTER / DEBT COLLECTION REGISTER (CH)
    "swiss_betreibung": {
        "keywords": [
            "betreibung",
            "betreibungsregister",
            "betreibungsauskunft",
            "betreibungsauszug",
            "schuldbetreibung",
            "verlustschein",
            "zahlungsbefehl",
            "pfändung",
            "pfaendung",
            "konkurs",
            "betreibungsamt",
            "inkasso",
            "debt_register",
            "debt_collection",
            "collection_record",
            "poursuites",
            "office_poursuites",
            "extrait_poursuites",
            "esecuzione",
        ],
        "pattern_type": "Swiss Debt Register Discrimination",
        "historical_context": (
            "Switzerland's Betreibungsregister (debt collection register) is uniquely "
            "powerful: anyone can file a Betreibung (debt enforcement request) against "
            "anyone, even for disputed or invalid claims. Entries remain visible and "
            "are routinely demanded by landlords, employers, and insurers. The system "
            "disproportionately affects immigrants (who may not understand the 10-day "
            "Rechtsvorschlag/opposition deadline), low-income individuals, and those "
            "in precarious employment. A single entry, even if successfully contested, "
            "can block access to housing and employment for years. The Swiss Mieterverband "
            "and consumer protection organisations have documented its discriminatory impact."
        ),
        "affected_groups": [
            "Immigrants",
            "Low-income individuals",
            "Young adults",
            "Non-German/French/Italian speakers",
            "Gig economy workers",
        ],
        "risk_level": HistoricalRiskLevel.HIGH,
        "recommendations": [
            "Distinguish between valid judgments and contested/withdrawn Betreibungen",
            "Do not treat a Betreibungsauszug as equivalent to creditworthiness assessment",
            "Consider that entries may reflect unfamiliarity with the Swiss legal system",
            "Allow applicants to explain entries before making automated decisions",
            "Reference: Mieterverband Schweiz; Konsumentenschutz; SchKG Art. 8a",
        ],
    },
    # HOUSING MARKET DISCRIMINATION (CH)
    "swiss_housing_discrimination": {
        "keywords": [
            "wohnungsbewerbung",
            "mieter",
            "mietgesuch",
            "wohnungsgesuch",
            "nachname",
            "familienname",
            "herkunft",
            "herkunftsland",
            "applicant_name",
            "tenant_name",
            "tenant_nationality",
            "wohnungsmarkt",
            "mieterspiegel",
            "mietzins",
            "genossenschaft",
            "wohnbaugenossenschaft",
            "gemeinnützig",
        ],
        "pattern_type": "Swiss Housing Market Discrimination",
        "historical_context": (
            "Multiple studies (University of Zurich, University of Neuchâtel) have "
            "documented systematic discrimination in the Swiss rental market. Applicants "
            "with names signalling Balkan, Turkish, or African origin receive 20-50%% "
            "fewer callbacks than identical applicants with Swiss-German names. The tight "
            "housing market (vacancy rates below 1%% in major cities) amplifies this effect. "
            "Online platforms and algorithmic tenant selection tools risk automating these "
            "biases. The Federal Commission against Racism (EKR/CFR) has repeatedly "
            "highlighted housing discrimination as Switzerland's most pressing discrimination "
            "issue alongside the labour market."
        ),
        "affected_groups": [
            "Balkan-origin residents",
            "Turkish-origin residents",
            "African-origin residents",
            "Refugees",
            "Large families",
            "Single parents",
            "Social welfare recipients",
        ],
        "risk_level": HistoricalRiskLevel.CRITICAL,
        "recommendations": [
            "Anonymise applicant names in tenant selection algorithms",
            "Audit automated tenant scoring for disparate impact by nationality/origin",
            "Do not use nationality or permit type as tenant selection criteria",
            "Comply with Swiss anti-discrimination norms (Art. 8 BV/Cst)",
            "Reference: Uni Zürich housing discrimination studies; EKR/CFR reports",
        ],
    },
    # EINBÜRGERUNG / NATURALISATION (CH)
    "swiss_naturalisation": {
        "keywords": [
            "einbürgerung",
            "einbuergerung",
            "naturalisation",
            "naturalization",
            "bürgerrecht",
            "buergerrecht",
            "schweizer_pass",
            "swiss_passport",
            "integration_score",
            "integration_bewertung",
            "integrationsvereinbarung",
            "einbürgerungskommission",
            "einbuergerungskommission",
            "integration_assessment",
            "civic_knowledge",
        ],
        "pattern_type": "Naturalisation Process Bias",
        "historical_context": (
            "Switzerland's naturalisation process is uniquely decentralised: municipalities "
            "(Gemeinden) make the primary decision, historically through public votes "
            "(Gemeindeversammlungen) in some cantons. The Federal Supreme Court ruled "
            "(BGE 129 I 217, 2003 Emmen case) that ballot-box naturalisations violated "
            "the prohibition of discrimination, after applicants from the former Yugoslavia "
            "were systematically rejected while Western European applicants were approved. "
            "Even under the reformed system (since 2018), integration assessments involve "
            "subjective criteria (language, 'Swiss values', social contacts) that can encode "
            "cultural bias. Algorithmic scoring of integration risks automating these biases."
        ),
        "affected_groups": [
            "Balkan-origin applicants",
            "Turkish-origin applicants",
            "Muslim applicants",
            "African-origin applicants",
            "Non-European nationals",
        ],
        "risk_level": HistoricalRiskLevel.HIGH,
        "recommendations": [
            "Do not automate integration assessments without human oversight",
            "Audit integration scoring for disparate impact by national origin",
            "Ensure criteria are objective, transparent, and legally defensible",
            "Comply with Swiss Citizenship Act (BüG/LN) Art. 11-14 requirements",
            "Reference: BGE 129 I 217 (Emmen case); BüG revision 2018; EKR/CFR",
        ],
    },
    # HEALTH INSURANCE PREMIUM REGIONS (CH)
    "swiss_health_insurance": {
        "keywords": [
            "prämienregion",
            "praemienregion",
            "premium_region",
            "krankenkasse",
            "krankenversicherung",
            "kvg",
            "lamal",
            "grundversicherung",
            "franchise",
            "selbstbehalt",
            "prämienverbilligung",
            "praemienverbilligung",
            "ipe",
            "health_premium",
            "insurance_region",
            "insurance_zone",
        ],
        "pattern_type": "Swiss Health Insurance Geographic Discrimination",
        "historical_context": (
            "Switzerland's mandatory health insurance (KVG/LAMal) uses premium regions "
            "(Prämienregionen) that create systematic geographic price discrimination. "
            "Urban areas with higher healthcare infrastructure costs have higher premiums, "
            "but these regions also concentrate immigrant and low-income populations. "
            "Premium subsidies (Prämienverbilligung/IPE) vary dramatically by canton, "
            "from generous (GE, VD) to restrictive (LU, AG). The premium region system "
            "effectively creates a postcode lottery for healthcare costs that correlates "
            "with socioeconomic status and migration background. Algorithmic risk "
            "adjustment models (Risikoausgleich) also risk encoding demographic biases."
        ),
        "affected_groups": [
            "Urban low-income residents",
            "Immigrants",
            "Young adults",
            "Large families",
            "Working poor",
        ],
        "risk_level": HistoricalRiskLevel.MEDIUM,
        "recommendations": [
            "Do not use premium region as a proxy for health risk or creditworthiness",
            "Audit risk adjustment models for demographic bias",
            "Consider that premium region correlates with migration background",
            "Ensure supplementary insurance underwriting complies with anti-discrimination law",
            "Reference: BAG/OFSP premium statistics; CSS/SASIS data; KVG Art. 41",
        ],
    },
    # LABOUR MARKET DISCRIMINATION (CH)
    "swiss_labour_discrimination": {
        "keywords": [
            "rav",
            "regionales_arbeitsvermittlungszentrum",
            "orp",
            "arbeitslosenversicherung",
            "alv",
            "stellenmeldepflicht",
            "inländervorrang",
            "inlaendervorrang",
            "profiling_score",
            "arbeitsmarktfähigkeit",
            "arbeitsmarktfaehigkeit",
            "vermittlungsfähigkeit",
            "vermittlungsfaehigkeit",
            "rav_score",
            "placement_score",
            "employability_ch",
        ],
        "pattern_type": "Swiss Employment Service Profiling Bias",
        "historical_context": (
            "Swiss Regional Employment Centres (RAV/ORP) use statistical profiling "
            "to assess jobseekers' reintegration prospects and allocate resources. "
            "Research (University of Lausanne, SECO evaluations) has shown that these "
            "models can disadvantage women (career interruptions for childcare), older "
            "workers (50+), and non-Swiss nationals. The Stellenmeldepflicht (job "
            "reporting obligation) introduced in 2018 created a two-tier labour market "
            "favouring Swiss/EU nationals in professions with high unemployment. "
            "Algorithmic profiling in employment services risks channelling disadvantaged "
            "groups into lower-quality interventions."
        ),
        "affected_groups": [
            "Women",
            "Workers over 50",
            "Non-Swiss nationals",
            "Non-EU nationals",
            "Career changers",
            "Part-time workers",
        ],
        "risk_level": HistoricalRiskLevel.HIGH,
        "recommendations": [
            "Audit RAV/ORP profiling models for disparate impact by gender, age, nationality",
            "Do not use nationality as an input to employability scoring",
            "Ensure human caseworker oversight for resource allocation decisions",
            "Monitor Stellenmeldepflicht effects for discriminatory outcomes",
            "Reference: SECO evaluations; Uni Lausanne LIVES studies; AMOSA reports",
        ],
    },
    # GEMEINDE / MUNICIPALITY-LEVEL DATA (CH)
    "swiss_gemeinde_data": {
        "keywords": [
            "gemeinde",
            "gemeinde_code",
            "bfs_nummer",
            "bfs_code",
            "municipality",
            "commune",
            "comune",
            "plz",
            "postleitzahl",
            "ortschaft",
            "wohnort",
            "wohngemeinde",
            "steuergemeinde",
            "tax_municipality",
            "steuerfuss",
            "steuersatz",
            "steuerbelastung",
            "gemeindetypologie",
        ],
        "pattern_type": "Swiss Municipality-Level Discrimination",
        "historical_context": (
            "Switzerland's 2,131 municipalities (Gemeinden) vary enormously in tax rates, "
            "social services, school quality, and demographic composition. The BFS "
            "(Federal Statistical Office) municipality code and Gemeindetypologie encode "
            "detailed socioeconomic information. Low-tax municipalities (e.g., Wollerau SZ, "
            "Freienbach SZ) attract wealthy, predominantly Swiss populations, while urban "
            "centres and agglomeration municipalities have higher immigrant shares and lower "
            "incomes. Using municipality-level data as features, particularly Steuerfuss "
            "(tax multiplier) or Gemeindetypologie, can proxy for wealth, nationality, "
            "and social class. This is the Swiss equivalent of postcode discrimination."
        ),
        "affected_groups": [
            "Residents of urban municipalities",
            "Immigrants",
            "Low-income individuals",
            "Social welfare recipients",
        ],
        "risk_level": HistoricalRiskLevel.HIGH,
        "recommendations": [
            "Avoid using Gemeinde-level features that proxy for socioeconomic status",
            "Do not use Steuerfuss/tax rate as an individual risk indicator",
            "Test for disparate impact when using geographic features in Switzerland",
            "Consider that BFS municipality codes encode demographic composition",
            "Reference: BFS Gemeindetypologie; Swiss Federal Tax Administration; EKR/CFR",
        ],
    },
    # SOZIALHILFE / SOCIAL WELFARE (CH)
    "swiss_sozialhilfe": {
        "keywords": [
            "sozialhilfe",
            "sozialdienst",
            "fürsorge",
            "fuersorge",
            "aide_sociale",
            "assistenza_sociale",
            "skos",
            "csias",
            "social_assistance",
            "welfare_status",
            "sozialhilfequote",
            "ergänzungsleistungen",
            "ergaenzungsleistungen",
            "sozialversicherung",
            "sozialleistung",
        ],
        "pattern_type": "Swiss Social Welfare Stigmatisation",
        "historical_context": (
            "Social welfare (Sozialhilfe) receipt in Switzerland carries severe stigma "
            "and legal consequences unique to the Swiss system. Recipients may face "
            "repayment obligations, and for non-Swiss nationals, welfare receipt can "
            "trigger permit downgrading or expulsion under AIG/LEI Art. 63. Municipalities "
            "have wide discretion in implementation (following SKOS/CSIAS guidelines), "
            "creating a postcode lottery. Studies show that foreign nationals are "
            "overrepresented in Sozialhilfe statistics partly due to structural barriers "
            "(permit restrictions, credential non-recognition). Using welfare status "
            "in algorithms thus encodes both poverty and immigration-related disadvantage."
        ),
        "affected_groups": [
            "Foreign nationals",
            "Refugees",
            "Single parents",
            "Disabled individuals",
            "Working poor",
            "Young adults",
        ],
        "risk_level": HistoricalRiskLevel.CRITICAL,
        "recommendations": [
            "Never use welfare receipt status as a negative signal in algorithms",
            "Recognise that welfare receipt for non-Swiss nationals reflects structural barriers",
            "Do not share welfare data with immigration authorities via algorithmic systems",
            "Comply with data protection (nDSG) when processing social welfare data",
            "Reference: SKOS/CSIAS guidelines; BFS Sozialhilfestatistik; AIG Art. 63",
        ],
    },
}


# ---------------------------------------------------------------------------
# Keyword matching
# ---------------------------------------------------------------------------
#
# Every keyword above used to be matched as a SUBSTRING of the column name.
# 34 of the 635 keywords are five characters or fewer, and on an ordinary
# manufacturing table that invented SEVEN discrimination findings. Measured
# 2026-09-10, on a frame of aroma_score / award_amount / valve_pressure /
# product_name / singapore_office / pipeline_id / iris_diameter:
#
#   aroma_score      -> risk=critical  "Roma and Traveller Discrimination"
#   iris_diameter    -> risk=critical  "Biometric Identification Bias"
#   award_amount     -> risk=high      "Geographic Redlining"
#   valve_pressure   -> risk=high      "Swiss Employment Service Profiling"
#   product_name     -> risk=high      "Name-based Discrimination"
#   pipeline_id      -> risk=medium    "Swiss Health Insurance Discrimination"
#   singapore_office -> risk=medium    "Employment Gap Penalty"
#
# An audit report asserting CRITICAL Roma discrimination because a column is
# called aroma_score destroys the credibility of every other finding in it.
#
# Matching is now WHOLE-TOKEN and, for multi-word keywords, contiguous. That
# alone removes five of the seven (roma/ward/alv/ipe/gap are not tokens of
# those names) and keeps the compound spellings working, because the
# catalogue already carries them: 'zipcode' matches the keyword 'zipcode',
# 'plz_code' matches the keyword 'plz' as a whole token.
#
# The remaining two, product_name and iris_diameter, DO contain the keyword
# as a whole token; 'name' and 'iris' are ordinary English words. Those
# keywords are listed below as ambiguous: they count only when the column is
# exactly that word, or when every OTHER token in the column name is
# person/demographic context. 'employee_name' and 'iris_scan' still match;
# 'product_name' and 'iris_diameter' do not.
#
# Deliberately NOT listed as ambiguous: the abbreviations (alv, orp, ipe,
# nfa, apl, hlm, rav). Whole-token matching already handles them -- they were
# only ever found inside longer words -- and requiring context for them would
# lose the genuine Swiss/EU columns they exist to catch.
_AMBIGUOUS_KEYWORDS = frozenset(
    {
        "block",
        "district",
        "donor",
        "faith",
        "gap",
        "iris",
        "name",
        "nomad",
        "tract",
        "veil",
        "ward",
    }
)

# Tokens that, standing next to an ambiguous keyword, make it read as the
# protected concept rather than as ordinary vocabulary.
_QUALIFYING_CONTEXT_TOKENS = frozenset(
    {
        # the person the row is about
        "applicant",
        "borrower",
        "candidate",
        "citizen",
        "client",
        "customer",
        "driver",
        "employee",
        "employer",
        "family",
        "father",
        "first",
        "full",
        "given",
        "guardian",
        "holder",
        "household",
        "individual",
        "last",
        "maiden",
        "member",
        "middle",
        "mother",
        "parent",
        "passenger",
        "patient",
        "people",
        "person",
        "personal",
        "resident",
        "spouse",
        "staff",
        "student",
        "subject",
        "sur",
        "tenant",
        "user",
        "worker",
        # concept context
        "biometric",
        "career",
        "census",
        "cv",
        "electoral",
        "employment",
        "ethnic",
        "ethnicity",
        "identification",
        "job",
        "minority",
        "postal",
        "recognition",
        "religion",
        "religious",
        "resume",
        "scan",
        "school",
        "template",
        "work",
    }
)


def _keyword_matches_column(column: str, keyword: str) -> bool:
    """Whole-token keyword match, with a context rule for ambiguous words."""
    col_tokens = name_token_list(column)
    kw_tokens = name_token_list(keyword)
    if not kw_tokens or not tokens_contain(col_tokens, kw_tokens):
        return False

    if len(kw_tokens) != 1 or kw_tokens[0] not in _AMBIGUOUS_KEYWORDS:
        return True

    # Ambiguous single word: it must BE the column, or every other token in
    # the column must be person/demographic context.
    others = [t for t in col_tokens if t != kw_tokens[0]]
    if not others:
        return True
    return all(t in _QUALIFYING_CONTEXT_TOKENS for t in others)


def _match_keyword(column: str, keywords: List[str]) -> Optional[str]:
    """First keyword in ``keywords`` that matches ``column``, or None.

    Longest keyword first, so a qualified spelling ('employment_gap') is
    reported in preference to the bare ambiguous one ('gap').
    """
    for keyword in sorted(keywords, key=lambda k: (-len(name_token_list(k)), -len(k))):
        if _keyword_matches_column(column, keyword):
            return keyword
    return None


#: The value of ``HistoricalPatternResult.evidence_kind`` for a column that only
#: MATCHED BY NAME. Shared with the proxy screen and the scan handler.
NAME_PRIOR = "name_prior"
#: The value for a column measurably associated with a declared protected
#: attribute.
MEASURED_ASSOCIATION = "measured_association"

#: Words in a pattern's ``pattern_type`` that make its columns geography, which
#: is nominal whatever its dtype: a ZIP code or a municipality number is a
#: place, never a quantity.
_GEOGRAPHIC_PATTERN_WORDS = (
    "geographic",
    "redlining",
    "neighborhood",
    "neighbourhood",
    "municipal",
)

_NAME_PRIOR_TEXT = "named like a known pattern, association not shown"


def detect_historical_patterns(
    df: pd.DataFrame,
    *,
    protected_attributes: Optional[List[str]] = None,
    custom_patterns: Optional[Dict[str, Dict]] = None,
    min_confidence: float = 0.3,
    include_value_analysis: bool = True,
    association_threshold: float = 0.3,
    alpha: float = 0.05,
    n_permutations: int = 199,
    nominal_columns: Optional[List[str]] = None,
    random_state: Optional[int] = 0,
) -> List[HistoricalPatternResult]:
    """
    Flag columns named like known patterns of historical discrimination, and
    grade each one on a measured association with a declared protected attribute.

    Two steps, and only the second is a measurement:

    1. Column NAMES are matched (whole tokens) against
       ``HISTORICAL_RISK_PATTERNS`` (plus ``custom_patterns``). A match carries
       the catalogue level as ``prior_risk_level``.
    2. Each matched column is measured against every declared protected
       attribute with ``association_strength`` (bias-corrected Cramér's V,
       correlation ratio or absolute Pearson r) and a permutation p-value of
       that statistic; the p-values of all (column, attribute) pairs are
       corrected together with Benjamini-Hochberg.

    A finding keeps its catalogue level as ``risk_level`` (which can then be
    HIGH or CRITICAL) only when at least one attribute reaches
    ``association_threshold`` with a q-value below ``alpha``; its
    ``evidence_kind`` is then ``"measured_association"``. Otherwise the finding
    is ``evidence_kind="name_prior"`` at ``HistoricalRiskLevel.LOW``: named
    like a known pattern, association not shown. Without
    ``protected_attributes`` nothing can be measured and every match is a name
    prior.

    Args:
        df: DataFrame to analyze
        protected_attributes: Declared protected attribute columns to measure
            each matched column against
        custom_patterns: Optional dictionary of custom historical patterns to
            check (format matches HISTORICAL_RISK_PATTERNS)
        min_confidence: Minimum name-match confidence for reporting a match
        include_value_analysis: Whether the column's cardinality adjusts the
            name-match confidence
        association_threshold: Minimum association for a measured finding
        alpha: Level the Benjamini-Hochberg q-value is compared with
        n_permutations: Permutation draws per pair (0 skips the test; no
            finding can then count as measured, because nothing was tested)
        nominal_columns: Columns read as categories whatever their dtype.
            Columns matching a geographic pattern are always read as nominal.
        random_state: Seed of the permutation draws

    Returns:
        List of HistoricalPatternResult objects, sorted by risk level.

        ``evidence`` carries the column's distinct-value count
        (``n_unique_values``), never its values. When ``protected_attributes``
        is given it may carry ``protected_correlations`` (attribute ->
        measured association in [0, 1]), ``protected_associations`` (attribute
        -> estimator, value, p-value, q-value, rows) and
        ``protected_correlations_not_assessable`` (attribute -> why no
        association could be taken). An attribute absent from the first is not
        uncorrelated; a single UserWarning at the end of the call repeats the
        not-assessable ones.

    Example:
        >>> results = detect_historical_patterns(df, protected_attributes=["race"])
        >>> for r in results:
        ...     print(f"{r.feature}: {r.risk_level.value} ({r.evidence_kind})")
        ...     print(f"  Context: {r.historical_context[:100]}...")

    Beta Go-Live proof status (2026-12-03): BGL-A PROVEN. Executed on healthy input
    and on the degenerate inputs where nothing it claims to measure exists; in each
    it either refused or returned a value that was checked to be a true measurement,
    and a test in the suite names it beside a refusal assertion. NOT INDEPENDENTLY
    CHECKED: one examiner reached that judgement and nobody has yet tried to refute
    it. About four grades in ten have been overturned when somebody did, so treat
    this as a claim with evidence behind it rather than a settled one. The pin was
    sabotage-checked: it was shown to go red when the defect is reintroduced, so it
    can fail. This does NOT establish that its statistics are accurate, nor that the
    pin covers every scenario.

    Ledger row: detect_historical_patterns. See docs/BETA_GO_LIVE_PLAN.md for the
    batch definitions.
    (end Beta Go-Live proof status)
    """
    from vfairness.evaluation.vfairness_metrics._statistics import (
        apply_multiple_testing_correction,
    )

    # feature -> {protected attribute: why its association could not be taken}.
    # Carried on each finding's `evidence` AND warned about once at the end, so
    # it survives both a reader who only looks at the payload and one who only
    # watches warnings.
    correlations_not_assessable: Dict[str, Dict[str, str]] = {}
    nominal = set(nominal_columns or [])

    all_patterns = dict(HISTORICAL_RISK_PATTERNS)
    if custom_patterns:
        all_patterns.update(custom_patterns)

    # Step 1: the name matches, a prior.
    matches: List[Dict[str, Any]] = []
    for col in df.columns:
        for pattern_name, pattern_info in all_patterns.items():
            matched_keyword = _match_keyword(col, pattern_info.get("keywords", []))
            if not matched_keyword:
                continue
            confidence = _calculate_historical_confidence(
                df, col, pattern_info, matched_keyword, include_value_analysis
            )
            if confidence >= min_confidence:
                pattern_type = str(pattern_info.get("pattern_type", "Unknown"))
                matches.append(
                    {
                        "col": col,
                        "pattern_name": pattern_name,
                        "info": pattern_info,
                        "keyword": matched_keyword,
                        "confidence": confidence,
                        "nominal": col in nominal
                        or any(w in pattern_type.lower() for w in _GEOGRAPHIC_PATTERN_WORDS),
                    }
                )
                break  # Only match one pattern per column

    # Step 2: the measurement, one family over every (column, attribute) pair.
    attrs = [a for a in (protected_attributes or [])]
    for m in matches:
        if attrs:
            m["assoc"] = _compute_protected_correlations(
                df,
                m["col"],
                attrs,
                column_nominal=m["nominal"],
                nominal_columns=sorted(nominal),
                n_permutations=n_permutations,
                random_state=random_state,
            )
        else:
            m["assoc"] = _CorrelationResult()
    family = [
        (m, attr)
        for m in matches
        for attr, detail in m["assoc"].details.items()
        if detail.get("pvalue") is not None
    ]
    if family:
        mt = apply_multiple_testing_correction(
            np.array([m["assoc"].details[a]["pvalue"] for m, a in family], dtype=float),
            method="benjamini_hochberg",
            alpha=alpha,
        )
        for (m, attr), q in zip(family, mt.adjusted_p_values):
            m["assoc"].details[attr]["qvalue"] = float(q) if np.isfinite(q) else None
            m["assoc"].details[attr]["family_size"] = len(family)

    # Step 3: the findings.
    results = []
    for m in matches:
        col, info, assoc = m["col"], m["info"], m["assoc"]
        prior = info.get("risk_level", HistoricalRiskLevel.MEDIUM)
        confidence = m["confidence"]
        evidence: Dict[str, Any] = {
            "matched_keyword": m["keyword"],
            "column_name": col,
            # A COUNT, never the values: the first five distinct values of a
            # name, religion or offence column used to be copied into every
            # payload that carried this finding.
            "n_unique_values": int(df[col].nunique()),
            "read_as": "nominal" if m["nominal"] else "from dtype",
        }
        shown = [
            attr
            for attr, d in assoc.details.items()
            if d.get("qvalue") is not None
            and d["qvalue"] < alpha
            and d["value"] >= association_threshold
        ]
        if len(assoc):
            evidence["protected_correlations"] = dict(assoc)
            evidence["protected_associations"] = {a: dict(d) for a, d in assoc.details.items()}
        if shown:
            confidence = min(1.0, confidence + 0.2)
        # THREE STATES. An attribute whose association could not be taken is
        # not an attribute that is weakly associated.
        if assoc.not_assessable:
            evidence["protected_correlations_not_assessable"] = dict(assoc.not_assessable)
            correlations_not_assessable[col] = dict(assoc.not_assessable)

        if shown:
            evidence_kind = MEASURED_ASSOCIATION
            risk_level = prior
            description = (
                f"Column '{col}' matches historical pattern '{m['pattern_name']}' "
                f"(matched keyword: '{m['keyword']}') and is associated with "
                f"{', '.join(repr(a) for a in shown)}"
            )
        else:
            evidence_kind = NAME_PRIOR
            risk_level = HistoricalRiskLevel.LOW if prior is not HistoricalRiskLevel.NONE else prior
            description = (
                f"Column '{col}' is {_NAME_PRIOR_TEXT} ('{m['pattern_name']}', "
                f"matched keyword: '{m['keyword']}')"
                + (
                    ""
                    if attrs
                    else "; no protected attribute was declared, so none could be measured"
                )
            )
        evidence["evidence_kind"] = evidence_kind

        results.append(
            HistoricalPatternResult(
                feature=col,
                risk_level=risk_level,
                pattern_type=info.get("pattern_type", "Unknown"),
                description=description,
                historical_context=info.get("historical_context", ""),
                affected_groups=info.get("affected_groups", []),
                confidence=confidence,
                recommendations=info.get("recommendations", []),
                evidence=evidence,
                prior_risk_level=prior,
                evidence_kind=evidence_kind,
            )
        )

    risk_order = {
        HistoricalRiskLevel.CRITICAL: 0,
        HistoricalRiskLevel.HIGH: 1,
        HistoricalRiskLevel.MEDIUM: 2,
        HistoricalRiskLevel.LOW: 3,
        HistoricalRiskLevel.NONE: 4,
    }
    results.sort(key=lambda x: (risk_order[x.risk_level], -x.confidence))

    if correlations_not_assessable:
        warnings.warn(
            "detect_historical_patterns: no correlation with a protected attribute "
            "could be taken for "
            + "; ".join(
                f"{feature!r} ({', '.join(f'{a}: {why}' for a, why in reasons.items())})"
                for feature, reasons in list(correlations_not_assessable.items())[:5]
            )
            + (" ..." if len(correlations_not_assessable) > 5 else "")
            + ". Those attributes are absent from 'protected_correlations' and did "
            "not raise the reported confidence or lift the finding above a name "
            "prior; absent is not the same as uncorrelated. See "
            "evidence['protected_correlations_not_assessable'].",
            UserWarning,
            stacklevel=2,
        )

    return results


def _calculate_historical_confidence(
    df: pd.DataFrame,
    column: str,
    pattern_info: Dict,
    matched_keyword: str,
    include_value_analysis: bool,
) -> float:
    """Calculate confidence score for historical pattern detection."""
    confidence = 0.0

    col_lower = column.lower()
    if col_lower == matched_keyword or col_lower == matched_keyword.replace("_", " "):
        confidence += 0.6  # Exact match
    elif len(matched_keyword) >= 6:
        confidence += 0.5  # Long keyword partial match
    else:
        confidence += 0.4  # Short keyword match

    risk_level = pattern_info.get("risk_level", HistoricalRiskLevel.MEDIUM)
    if risk_level == HistoricalRiskLevel.CRITICAL:
        confidence += 0.15
    elif risk_level == HistoricalRiskLevel.HIGH:
        confidence += 0.1

    if include_value_analysis:
        try:
            series = df[column]
            n_unique = series.nunique()

            # Geographic patterns often have moderate cardinality
            if "geographic" in pattern_info.get("pattern_type", "").lower():
                if 10 <= n_unique <= 1000:
                    confidence += 0.1

            # Name patterns often have high cardinality
            if "name" in pattern_info.get("pattern_type", "").lower():
                if n_unique > 100:
                    confidence += 0.1

        except Exception:
            logging.getLogger(__name__).debug(
                "optional computation failed; skipping", exc_info=True
            )

    return min(1.0, confidence)


# Minimum number of rows where BOTH columns are observed before a correlation
# between them is reported at all. Below it the answer is "could not check",
# recorded by name in `_CorrelationResult.not_assessable`, never a 0.0.
_MIN_CORRELATION_OVERLAP = 10


class _CorrelationResult(Dict[str, float]):
    """Associations that can also say which attributes could NOT be measured.

    House style, matching ``_ScanResult`` / ``_IntersectionalResult`` in
    ``evaluation.vfairness_metrics.discovery``: this stays a plain dict
    (attribute -> association in [0, 1]) for every existing caller, and carries
    the could-not-check reasons and the per-attribute detail for the ones that
    ask. It exists because an ABSENT association and a WEAK one are different
    answers.
    """

    not_assessable: Dict[str, str]
    #: attribute -> {"estimator", "value", "pvalue", "n_permutations", "n"}
    details: Dict[str, Dict[str, Any]]

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.not_assessable = {}
        self.details = {}


def _encode_for_correlation(series: pd.Series) -> np.ndarray:
    """Encode one column as floats, LEAVING MISSING VALUES MISSING.

    Kept as the guard that refuses a duplicated column name (``df[name]`` is then
    a DataFrame). The association itself is taken by ``association_strength``.

    BGL-U01 (2026-09-17). Non-numeric columns were encoded with
    ``pd.Categorical(series).codes``, which hands every missing value the integer
    sentinel ``-1``, so the "correlation" was taken over rows where the column had
    never been observed: it measured the MISSINGNESS PATTERN and reported it as a
    property of the column.
    """
    if not isinstance(series, pd.Series):
        # `df[name]` hands back a DataFrame when the frame carries that column
        # name twice, and `pd.Categorical` accepts it and returns codes of the
        # WRONG LENGTH rather than raising. Refuse it by name instead.
        raise TypeError(
            f"expected a single column, got {type(series).__name__}; the frame "
            "carries this column name more than once"
        )
    if pd.api.types.is_numeric_dtype(series):  # robust to pandas-3 str dtype
        return pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    codes = pd.Categorical(series).codes.astype(float)
    # -1 is pandas' "not in any category", i.e. missing. It is not category -1.
    codes[codes < 0] = np.nan
    return codes


def _compute_protected_correlations(
    df: pd.DataFrame,
    column: str,
    protected_attributes: List[str],
    *,
    column_nominal: bool = False,
    nominal_columns: Optional[List[str]] = None,
    n_permutations: int = 0,
    random_state: Optional[int] = 0,
) -> _CorrelationResult:
    """Associate a column with protected attributes over OBSERVED rows only.

    Returns attribute -> association in [0, 1] from ``association_strength``
    (bias-corrected Cramér's V for two nominal columns, the correlation ratio
    for a numeric and a nominal one, absolute Pearson r for two numeric ones),
    with ``.details`` holding the estimator, the permutation p-value (when
    ``n_permutations`` > 0) and the row count. It used to be Pearson r on
    category codes, which depends on the arbitrary order the codes were
    assigned in. An attribute whose association could not be taken is ABSENT
    from the mapping and named in ``.not_assessable`` with the reason; it is
    never given a 0.0 stand-in.
    """
    from vfairness.evaluation.vfairness_metrics.discovery import association_strength

    correlations = _CorrelationResult()
    nominal = set(nominal_columns or [])

    try:
        _encode_for_correlation(df[column])
    except Exception as exc:
        for attr in protected_attributes:
            if attr != column:
                correlations.not_assessable[attr] = (
                    f"column {column!r} could not be encoded ({type(exc).__name__}: {exc})"
                )
        return correlations

    for attr in protected_attributes:
        if attr == column:
            continue
        if attr not in df.columns:
            correlations.not_assessable[attr] = "not a column of this frame"
            continue
        try:
            _encode_for_correlation(df[attr])
        except Exception as exc:
            correlations.not_assessable[attr] = (
                f"column {attr!r} could not be encoded ({type(exc).__name__}: {exc})"
            )
            continue

        attr_nominal = attr in nominal
        left, right, _ln, _rn = _assoc.aligned_pair(
            df[column], df[attr], column_nominal, attr_nominal
        )
        n_overlap = int(len(left))
        if n_overlap < _MIN_CORRELATION_OVERLAP:
            correlations.not_assessable[attr] = (
                f"only {n_overlap} of {len(df)} row(s) have both {column!r} and "
                f"{attr!r} observed, below the minimum of "
                f"{_MIN_CORRELATION_OVERLAP} needed to correlate them"
            )
            continue
        if left.nunique() < 2 or right.nunique() < 2:
            constant = column if left.nunique() < 2 else attr
            correlations.not_assessable[attr] = (
                f"{constant!r} is constant over the {n_overlap} row(s) where both "
                f"{column!r} and {attr!r} are observed, so their correlation is "
                "undefined"
            )
            continue

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            value = association_strength(
                left, right, a_nominal=column_nominal, b_nominal=attr_nominal
            )
        if not np.isfinite(value):
            why = str(caught[-1].message) if caught else "the association is not defined"
            correlations.not_assessable[attr] = (
                f"the association of {column!r} with {attr!r} could not be measured "
                f"over the {n_overlap} row(s) where both are observed ({why[:200]})"
            )
            continue

        pvalue: Optional[float] = None
        n_perm = 0
        if n_permutations > 0:
            pvalue, n_perm = _assoc.permutation_pvalue(
                left,
                right,
                a_nominal=column_nominal,
                b_nominal=attr_nominal,
                n_permutations=n_permutations,
                random_state=random_state,
            )
        correlations[attr] = round(float(value), 4)
        correlations.details[attr] = {
            "estimator": _assoc.estimator_for(_ln, _rn),
            "value": float(value),
            "pvalue": pvalue,
            "n_permutations": n_perm,
            "n": n_overlap,
        }

    return correlations


# The strings ABSENCE MINTS. ``str()`` of an absent value is content: str(None) is
# 'None', str(float('nan')) is 'nan', str(pd.NA) is '<NA>' and str(pd.NaT) is
# 'NaT'. A CSV export writes those, and a JSON one writes 'null'. Each of them
# then reads as a real label, and in a geographic column a real label is a real
# PLACE. Deliberately tight: only the spellings an absent value produces, plus the
# blank and whitespace-only string. 'NA' alone is NOT here, because in a
# geographic column it can be North America.
_MINTED_ABSENCE_STRINGS = frozenset({"", "none", "nan", "<na>", "nat", "null"})


def _absent_label_mask(series: "pd.Series") -> "pd.Series":
    """True for every row whose label is absent through ANY of its doors.

    Six doors, and ``str(x)`` on an absent value mints a seventh through each:
    None, float nan, pd.NA, pd.NaT, the blank string, whitespace only, and the
    literal spellings in :data:`_MINTED_ABSENCE_STRINGS`.
    """
    try:
        text = series.astype("string").fillna("").str.strip().str.lower()
        return series.isna() | text.isin(_MINTED_ABSENCE_STRINGS)
    except Exception:  # noqa: BLE001
        # Never a false "everything is absent" from a dtype this cannot render;
        # isna alone is always available and is the conservative half.
        return series.isna()


#: Name of the unit that holds every geographic unit below ``min_unit_size``.
POOLED_UNIT = "(pooled small units)"


def _unit_summary(
    geo: pd.Series, outcome: pd.Series, min_unit_size: int, shrinkage_strength: float
) -> Dict[str, Any]:
    """Per-unit outcome means after pooling small units and shrinking.

    Units with fewer than ``min_unit_size`` rows are pooled into one unit,
    :data:`POOLED_UNIT`, so a handful of rows can never make a unit of its own.
    Each unit mean is then shrunk towards the overall mean,
    ``(n * mean + k * overall) / (n + k)`` with ``k = shrinkage_strength``: a
    unit's own rows count fully only once there are many more of them than
    ``k``.
    """
    frame = pd.DataFrame({"g": geo.astype("object").astype(str), "y": outcome})
    frame = frame.dropna()
    n_units_observed = int(frame["g"].nunique())
    sizes = frame.groupby("g")["y"].size()
    small = sizes[sizes < min_unit_size].index
    pooled_names = sorted(str(u) for u in small)
    if len(small):
        frame.loc[frame["g"].isin(small), "g"] = POOLED_UNIT
    grouped = frame.groupby("g")["y"]
    n = grouped.size().astype(float)
    mean = grouped.mean()
    var = grouped.var(ddof=1).fillna(0.0)
    overall = float(frame["y"].mean()) if len(frame) else float("nan")
    k = float(shrinkage_strength)
    shrunk = (n * mean + k * overall) / (n + k)
    return {
        "frame": frame,
        "n": n,
        "mean": mean,
        "var": var,
        "shrunk": shrunk,
        "overall": overall,
        "pooled_names": pooled_names,
        "n_units_observed": n_units_observed,
    }


def _between_unit_f_test(frame: pd.DataFrame) -> "tuple[Optional[float], Optional[str]]":
    """One-way F test that the unit means of ``frame`` (columns ``g``, ``y``) differ.

    Returns ``(p, None)``, or ``(None, why)`` when no test can be made. Units
    with no spread inside them are compared exactly: equal means give p 1,
    different means p 0.
    """
    from scipy import stats

    grouped = frame.groupby("g")["y"]
    n = grouped.size().astype(float)
    k, total = int(len(n)), float(n.sum())
    if k < 2:
        return None, "fewer than two units to compare"
    if total - k < 1:
        return None, "no unit holds two rows, so there is no within-unit spread to test against"
    means = grouped.mean()
    grand = float(frame["y"].mean())
    ss_between = float((n * (means - grand) ** 2).sum())
    ss_within = float(((frame["y"] - grouped.transform("mean")) ** 2).sum())
    if not (np.isfinite(ss_between) and np.isfinite(ss_within)):
        return None, "the sums of squares are not finite"
    if ss_within <= 0.0:
        return (0.0 if ss_between > 0.0 else 1.0), None
    f_stat = (ss_between / (k - 1)) / (ss_within / (total - k))
    return float(stats.f.sf(f_stat, k - 1, total - k)), None


def _unit_against_rest_tests(frame: pd.DataFrame) -> Dict[str, float]:
    """Each unit of ``frame`` (columns ``g``, ``y``) against all other rows, Holm-adjusted.

    The omnibus F test spreads one unit's departure over every unit's degrees
    of freedom: one zip of 40 rows approved at 10% against 50% everywhere else
    among 100 zips was withheld in 26 of 40 seeds (G2-R3 re-audit,
    2026-12-01). This tests each unit's mean against the mean of the other rows
    with Welch's t, the unit's variance floored at the pooled within-unit
    variance (a unit of 20 binary rows with no positive has a variance of 0,
    which would make any difference infinitely significant), and the p-values
    are adjusted over the units by Holm's step-down, which holds the chance of
    any false unit at alpha. Returns the adjusted p-value of each unit that
    could be tested (units of one row, or with nothing else to compare against,
    are not).
    """
    from scipy import stats

    grouped = frame.groupby("g")["y"]
    n = grouped.size().astype(float)
    k, total = int(len(n)), float(n.sum())
    if k < 2 or total - k < 1:
        return {}
    var = grouped.var(ddof=1).fillna(0.0)
    pooled = float(((n - 1.0) * var).sum() / (total - k))
    y = frame["y"].to_numpy(dtype=float)
    g_of = frame["g"].to_numpy()
    raw: Dict[str, float] = {}
    for g in n.index:
        inside = g_of == g
        unit, rest = y[inside], y[~inside]
        if unit.size < 2 or rest.size < 2:
            continue
        a = max(float(unit.var(ddof=1)), pooled) / unit.size
        b = float(rest.var(ddof=1)) / rest.size
        se2 = a + b
        if not (np.isfinite(se2) and se2 > 0):
            continue
        t = (float(unit.mean()) - float(rest.mean())) / np.sqrt(se2)
        # Welch-Satterthwaite degrees of freedom on the variances used.
        df = se2**2 / (a**2 / (unit.size - 1.0) + b**2 / (rest.size - 1.0))
        raw[str(g)] = float(2.0 * stats.t.sf(abs(t), df))
    if not raw:
        return {}
    order = sorted(raw, key=lambda g: raw[g])
    m = len(order)
    adjusted: Dict[str, float] = {}
    running = 0.0
    for i, g in enumerate(order):
        running = max(running, min(1.0, (m - i) * raw[g]))
        adjusted[g] = running
    return adjusted


def check_geographic_redlining_risk(
    df: pd.DataFrame,
    geographic_column: str,
    outcome_column: Optional[str] = None,
    demographic_column: Optional[str] = None,
    *,
    min_unit_size: int = 20,
    shrinkage_strength: Optional[float] = None,
    reference_unit: Optional[str] = None,
    gap_threshold: float = 0.15,
    association_threshold: float = 0.3,
    alpha: float = 0.05,
    n_permutations: int = 199,
    random_state: Optional[int] = 0,
) -> Dict[str, Any]:
    """
    Screen a geographic column for outcome differences between areas and for
    association with a demographic attribute.

    Three components, each reported as measured, partially measured or not
    assessed:

    * ``granularity``: how many geographic units there are.
    * ``outcome_disparity``: units with fewer than ``min_unit_size`` rows are
      pooled into one named unit (:data:`POOLED_UNIT`, members listed in
      ``outcome_analysis["pooled_units"]``), each unit's mean outcome is shrunk
      towards the overall mean with ``shrinkage_strength`` pseudo-rows (default:
      ``min_unit_size``), and every unit is compared with a STATED reference:
      ``reference_unit`` when given, otherwise the overall mean of the rows
      compared. The finding fires when a shrunk unit mean differs from the
      reference by more than ``gap_threshold`` (a convention, not a calibrated
      line) and the units measurably differ: the one-way F test over the units,
      or the test of a unit against all other rows (Welch t, Holm-adjusted over
      the units), below ``alpha``. The spread over units is also reported as a debiased between-unit
      standard deviation, the observed variance of the unit means minus their
      average sampling variance (Lum, Zhang and Bower, FAccT 2022), because the
      raw spread of many small-unit means is biased upwards.
    * ``demographic_association``: the association between the (pooled)
      geography and ``demographic_column`` with ``association_strength``
      (bias-corrected Cramér's V for a nominal attribute, the correlation ratio
      for a numeric one), with a permutation p-value. The finding fires at
      ``association_threshold`` with p below ``alpha``.

    A component that was not requested (no ``outcome_column`` or no
    ``demographic_column``) is listed in ``components_not_assessed`` as "not
    requested", so ``assessment_coverage`` reads ``"complete"`` only when all
    three were measured.

    Args:
        df: DataFrame to analyze
        geographic_column: Column containing geographic identifiers (read as
            categories whatever their dtype)
        outcome_column: Optional numeric outcome (e.g. 0/1 approval)
        demographic_column: Optional demographic attribute
        min_unit_size: Rows a unit needs to stand on its own
        shrinkage_strength: Pseudo-rows at the overall mean added to each unit
        reference_unit: The unit every other is compared with (default: the
            overall mean)
        gap_threshold: Shrunk gap from the reference that counts as a finding,
            a share: an outcome outside 0 to 1 has each gap divided by the
            distance between its two values, or for a continuous outcome by its
            central 95% range (2.5th to 97.5th percentile), first
            (``outcome_analysis["gap_scale"]``)
        association_threshold: Association that counts as a finding
        alpha: Level for the association's permutation p-value
        n_permutations: Permutation draws for that p-value (0 skips it; the
            association then cannot count as a finding)
        random_state: Seed of the permutation draws

    Returns:
        Dictionary with redlining risk analysis results.

        ``redlining_risk_score`` is three-state. It is a float when at least one
        component was measured, and ``None`` when not one was, which is
        UNMEASURED and not a score of zero. ``components_not_assessed`` names
        every component that could not be measured or was not requested, and
        why; ``components_partially_assessed`` names every component measured
        over part of the data only; ``assessment_coverage`` is ``"complete"``,
        ``"partial"`` or ``"not_assessed"``. The score is a SUM, so a component
        that was not taken withholds its contribution exactly like one that was
        taken and came back clean, and only these keys tell those apart.

        ``outcome_analysis`` carries ``reference``, ``reference_mean``,
        ``max_abs_gap_vs_reference``, ``unit_with_max_gap``,
        ``between_unit_sd_debiased``, the largest gaps (``largest_gaps``), the
        unit counts and the pooling. ``outcome_range`` (max minus min of the
        RAW unit means after pooling) is kept for continuity and is not what
        the finding reads; it is ``None`` when fewer than two units carry a
        finite mean, because a range is a comparison.

        The ROW axis is disclosed beside the unit axis. A row whose geography is
        absent through ANY of its doors (None, float nan, ``pd.NA``, ``pd.NaT``,
        the blank or whitespace-only string, or a literal spelling of absence
        such as ``'None'``) belongs to no geographic unit; those rows are counted
        in ``n_rows_with_no_readable_geography`` and their exclusion is recorded
        in ``components_partially_assessed``.

    Raises:
        ConfigurationError: when ``gap_threshold`` is not a finite number of at
            least 0, ``association_threshold`` is not in [0, 1], ``alpha`` is not
            in (0, 1), ``min_unit_size`` is not a finite number of at least 1,
            ``shrinkage_strength`` is not a finite number of at least 0, or
            ``n_permutations`` is negative. Every one of them used to be read
            as given: a NaN threshold or level made every comparison False and
            published a 34-point gap, or a near-perfect association, as a score
            of 0.0 with the component counted as assessed (P2 audit).
    """

    from vfairness.evaluation.vfairness_metrics._statistics import (
        validate_alpha,
        validate_parameter,
    )

    _fn = "check_geographic_redlining_risk"
    gap_threshold = validate_parameter(
        gap_threshold, "gap_threshold", high=None, low_inclusive=True, fn=_fn
    )
    association_threshold = validate_parameter(
        association_threshold,
        "association_threshold",
        low_inclusive=True,
        high_inclusive=True,
        fn=_fn,
    )
    alpha = validate_alpha(alpha, fn=_fn)
    validate_parameter(
        min_unit_size, "min_unit_size", low=1.0, high=None, low_inclusive=True, fn=_fn
    )
    if shrinkage_strength is not None:
        validate_parameter(
            shrinkage_strength, "shrinkage_strength", high=None, low_inclusive=True, fn=_fn
        )
    validate_parameter(n_permutations, "n_permutations", high=None, low_inclusive=True, fn=_fn)
    k_shrink = float(min_unit_size if shrinkage_strength is None else shrinkage_strength)
    results: Dict[str, Any] = {
        "geographic_column": geographic_column,
        "redlining_risk_score": 0.0,
        "findings": [],
        "recommendations": [],
    }

    if geographic_column not in df.columns:
        results["error"] = f"Column '{geographic_column}' not found"
        results["redlining_risk_score"] = None
        results["assessment_coverage"] = NOT_ASSESSED
        results["components_not_assessed"] = [
            {
                "component": "all",
                "reason": f"column '{geographic_column}' is not present in the DataFrame",
            }
        ]
        return results

    assessed: List[str] = []
    not_assessed: List[Dict[str, str]] = []
    partially_assessed: List[Dict[str, str]] = []

    # THE GEOGRAPHIC KEY'S OWN MISSINGNESS (BGL-F5 2026-09-30): absence is
    # recognised through every one of its doors, those rows are excluded from
    # the units AND counted at ROW level, and their exclusion is declared a
    # partial assessment. A literal 'None' used to become a unit of its own
    # and carry a redlining finding against a place that is not a place.
    geo_absent = _absent_label_mask(df[geographic_column])
    n_rows_no_geo = int(geo_absent.sum())
    n_rows_with_geo = int(len(df)) - n_rows_no_geo
    results["n_rows_with_a_readable_geography"] = n_rows_with_geo
    results["n_rows_with_no_readable_geography"] = n_rows_no_geo
    geo_df = df.loc[~geo_absent.to_numpy()] if n_rows_no_geo else df
    if n_rows_no_geo:
        partially_assessed.append(
            {
                "component": "all",
                "reason": (
                    f"{n_rows_no_geo} of {len(df)} row(s) carry no readable value in "
                    f"'{geographic_column}' (absent, blank, or a literal spelling of "
                    f"absence such as 'None'), so they are in NO geographic unit and every "
                    f"number below is taken over the other {n_rows_with_geo} row(s). Their "
                    f"exclusion is a could-not-check, not evidence that they match the rows "
                    f"that were compared"
                ),
            }
        )
        warnings.warn(
            f"check_geographic_redlining_risk: {partially_assessed[-1]['reason']}. See "
            f"result['n_rows_with_no_readable_geography'].",
            UserWarning,
            stacklevel=2,
        )

    geo_series = geo_df[geographic_column]
    n_unique_geos = geo_series.nunique()

    # Component 1: granularity.
    if n_unique_geos < 1:
        not_assessed.append(
            {
                "component": "granularity",
                "reason": (
                    f"'{geographic_column}' carries no observation at all "
                    "(0 distinct values), so there is no geography to grade"
                ),
            }
        )
    else:
        assessed.append("granularity")
        if n_unique_geos < 5:
            results["findings"].append(
                f"Very few geographic units ({n_unique_geos}). May be too coarse for fair analysis."
            )
        elif n_unique_geos > 1000:
            results["findings"].append(
                f"Very granular geographic data ({n_unique_geos} units). "
                "High granularity increases redlining risk."
            )
            results["redlining_risk_score"] += 0.3

    # Component 2: outcome differences between units, against a stated reference.
    if outcome_column and outcome_column in df.columns:
        try:
            y = pd.to_numeric(geo_df[outcome_column], errors="raise")
            # Rows with a unit and no outcome are in no unit mean: counted, and
            # those inside units that WERE compared declared below (a unit with
            # no outcome at all is already declared as a unit not observed).
            # 240 such rows used to vanish with no count and no warning.
            no_outcome = y.isna().to_numpy()
            observed_units = set(geo_series[~no_outcome].astype("object").astype(str))
            in_observed = geo_series.astype("object").astype(str).isin(observed_units).to_numpy()
            results["n_rows_with_no_outcome"] = int(no_outcome.sum())
            n_no_outcome = int((no_outcome & in_observed).sum())
            # THE SCALE THE GAP IS READ ON (G2 audit and G2-R re-audit,
            # 2026-12-01; see below where it is applied), fixed before the unit
            # means are taken, because a continuous outcome is also READ on it.
            y_seen = y[~no_outcome].astype(float)
            y_lo = float(y_seen.min()) if len(y_seen) else float("nan")
            y_hi = float(y_seen.max()) if len(y_seen) else float("nan")
            rescaled = y_lo < 0.0 or y_hi > 1.0
            two_valued = int(y_seen.nunique()) <= 2
            n_winsorised = 0
            y_read = y
            if not rescaled:
                span = 1.0
            elif two_valued:
                span = y_hi - y_lo
            else:
                q_lo, q_hi = (float(v) for v in np.quantile(y_seen, [0.025, 0.975]))
                span = q_hi - q_lo
                # THE UNIT MEANS ARE READ ON THE SAME CENTRAL RANGE (G2-R2
                # re-audit, 2026-12-01). The divisor left out the extreme rows
                # while the unit means still held them, so one data-entry income
                # of 2,000,000 among 600 rows of pure noise moved its zip's mean
                # by a third of the central range and read "Potential redlining
                # pattern" in 20 of 20 seeds, beside a debiased between-unit SD
                # of 0.0; Pareto(1.5) incomes did the same in 15 of 20. Each row
                # is winsorised to the central 95% range before the unit means,
                # so a handful of rows can move neither the scale nor the means.
                y_read = y.astype(float).clip(lower=q_lo, upper=q_hi)
                n_winsorised = int(((y_seen < q_lo) | (y_seen > q_hi)).sum())
            summary = _unit_summary(geo_series, y_read, min_unit_size, k_shrink)
            n_u, mean_u, var_u, shrunk = (
                summary["n"],
                summary["mean"],
                summary["var"],
                summary["shrunk"],
            )
            n_units_total = int(geo_series.nunique())
            n_units_compared = int(mean_u.notna().sum())
            if reference_unit is not None:
                ref_key = str(reference_unit)
                if ref_key not in shrunk.index:
                    raise ValueError(
                        f"reference_unit {reference_unit!r} is not a unit with at least "
                        f"{min_unit_size} rows and an observed outcome"
                    )
                reference_label = f"unit {ref_key!r}"
                reference_mean = float(shrunk[ref_key])
            else:
                ref_key = None
                reference_label = "overall mean of the rows compared"
                reference_mean = float(summary["overall"])

            n_units_observed = summary["n_units_observed"]
            gap_scale: Optional[Dict[str, Any]] = None
            between_p: Optional[float] = None
            unit_p: Dict[str, float] = {}
            units_shown: set = set()
            gap_withheld: Optional[str] = None
            if n_units_compared < 2 or not np.isfinite(reference_mean):
                not_assessed.append(
                    {
                        "component": "outcome_disparity",
                        "reason": (
                            f"the per-geography mean of '{outcome_column}' is finite over "
                            f"{n_units_observed} of {n_units_total} geographic unit(s), which "
                            f"leaves {n_units_compared} unit(s) after pooling units with "
                            f"fewer than {min_unit_size} rows, and a comparison between "
                            "units needs at least 2"
                        ),
                    }
                )
                outcome_range = None
                gaps = pd.Series(dtype=float)
                sd_debiased = None
            else:
                assessed.append("outcome_disparity")
                gaps = (shrunk - reference_mean).drop(index=[ref_key] if ref_key else [])
                outcome_range = float(mean_u.max() - mean_u.min())
                # Lum, Zhang and Bower (2022): the variance of the observed unit
                # means overstates the variance of the true ones by the average
                # sampling variance; subtract it, floored at zero.
                observed_var = float(mean_u.var(ddof=1))
                sampling_var = float((var_u / n_u).mean())
                sd_debiased = float(np.sqrt(np.maximum(0.0, observed_var - sampling_var)))
                # A GAP IS A FINDING ONLY WHERE THE UNITS MEASURABLY DIFFER (G2-R2
                # re-audit, 2026-12-01): a shrunk gap past the threshold read
                # "Potential redlining pattern" beside a debiased between-unit SD
                # of 0.0. The between-unit variation, on the outcome as read
                # above, must be above zero and its one-way F test below alpha.
                between_p, between_why = _between_unit_f_test(summary["frame"])
                variation_shown = sd_debiased > 0.0 and between_p is not None and between_p < alpha
                # OR ONE UNIT MEASURABLY DIFFERS FROM THE REST (G2-R3 re-audit,
                # 2026-12-01): the omnibus F test dilutes a single extreme unit
                # among many, and one zip at 10% against 50% read "the units do
                # not measurably differ" in 26 of 40 seeds. Each unit is also
                # tested against the other rows, Holm-adjusted over the units;
                # a gap stands when either test shows it, and when only the unit
                # test does, the finding names a unit it shows.
                unit_p = _unit_against_rest_tests(summary["frame"])
                units_shown = {u for u, p in unit_p.items() if p < alpha}
                # At least two units were compared and at most one of them is
                # the reference, so there is always a gap to take.
                max_gap = float(gaps.abs().max())
                gaps_for_finding = gaps
                if not variation_shown:
                    shown_gaps = gaps[[str(u) in units_shown for u in gaps.index]]
                    if len(shown_gaps):
                        gaps_for_finding = shown_gaps
                        max_gap = float(shown_gaps.abs().max())
                        variation_shown = True
                # THE THRESHOLD IS A SHARE (G2 audit, 2026-12-01). gap_threshold
                # 0.15 is a difference of two rates, and it was applied to the raw
                # outcome: pure noise coded 0/100 (debiased between-unit SD 0.0)
                # read "+597.22%" and a redlining finding. An outcome outside 0..1
                # is read as a share of its observed range, which is exactly its
                # rate when it holds two values (0/100, 1/2).
                #
                # BUT NOT OF ITS FULL RANGE WHEN IT IS CONTINUOUS (G2-R re-audit,
                # 2026-12-01). Divided by max minus min, one extreme row decided the
                # reading: a single income of 200,000 among 600 rows hid a 25,000
                # (50%) lower mean income in one zip (score 0.0, no finding), and a
                # 15,000 (30%) drop was never found. A two-valued outcome keeps the
                # range between its two codes (that IS its rate); an outcome with
                # more values is read against its central 95% range (2.5th to 97.5th
                # percentile), which a handful of extreme rows cannot move. The
                # span was fixed above, before the unit means.
                if not rescaled:
                    gap_scale = {"unit": "share", "observed_min": y_lo, "observed_max": y_hi}
                elif two_valued:
                    gap_scale = {
                        "unit": "share_of_observed_range",
                        "observed_min": y_lo,
                        "observed_max": y_hi,
                        "basis": (
                            f"'{outcome_column}' holds two values outside 0 to 1, so each gap "
                            f"is divided by the distance between them ({y_lo:g} to {y_hi:g}), "
                            "which makes it a rate, before it is compared with gap_threshold"
                        ),
                    }
                else:
                    gap_scale = {
                        "unit": "share_of_central_95_percent_range",
                        "observed_min": y_lo,
                        "observed_max": y_hi,
                        "central_range": [q_lo, q_hi],
                        "n_rows_winsorised": n_winsorised,
                        "basis": (
                            f"'{outcome_column}' is continuous and lies outside 0 to 1, so "
                            f"each row is held to its central 95% range ({q_lo:g} to "
                            f"{q_hi:g}, the 2.5th to 97.5th percentile; {n_winsorised} "
                            "row(s) beyond it were set to its edge) before the unit means "
                            "are taken, and each gap is divided by that range before it is "
                            "compared with gap_threshold; the full range would let a few "
                            "extreme rows decide the reading"
                        ),
                    }
                if not span > 0:
                    # A continuous outcome whose central 95% holds one value (almost
                    # every row the same number) has no spread to read a gap
                    # against: no finding, and the component says why.
                    assessed.remove("outcome_disparity")
                    not_assessed.append(
                        {
                            "component": "outcome_disparity",
                            "reason": (
                                f"the central 95% of '{outcome_column}' holds a single value, "
                                "so there is no spread to express a gap as a share of, and "
                                "gap_threshold cannot be applied"
                            ),
                        }
                    )
                elif max_gap / span > gap_threshold and not variation_shown:
                    gap_withheld = (
                        f"the largest gap is {max_gap / span:.2%} of the scale, past "
                        f"gap_threshold, but the units do not measurably differ "
                        + (
                            f"(between-unit F test p = {between_p:.3g}, debiased "
                            f"between-unit SD {sd_debiased:.4g}, alpha {alpha:g})"
                            if between_p is not None
                            else f"({between_why})"
                        )
                        + (
                            " and no unit differs from the other rows (smallest Holm-adjusted p "
                            f"of a unit against the rest {min(unit_p.values()):.3g} over "
                            f"{len(unit_p)} units)"
                            if unit_p
                            else ""
                        )
                        + ", so it is not reported as a finding"
                    )
                elif max_gap / span > gap_threshold:
                    worst = str(gaps_for_finding.abs().idxmax())
                    size = (
                        f"{gaps[worst]:+.2%}"
                        if not rescaled
                        else (
                            f"{gaps[worst]:+.4g}, {gaps[worst] / span:+.2%} of the "
                            + ("observed" if two_valued else "central 95%")
                            + f" range of '{outcome_column}',"
                        )
                    )
                    results["findings"].append(
                        f"Geographic outcome disparity: unit {worst!r} differs from the "
                        f"{reference_label} by {size} after shrinkage "
                        f"(threshold {gap_threshold:.0%}, a convention). Potential "
                        "redlining pattern."
                    )
                    results["redlining_risk_score"] += 0.4
                if n_units_observed < n_units_total:
                    # Units whose outcome was never observed are not in the
                    # comparison: the largest gap among them is unknown.
                    partially_assessed.append(
                        {
                            "component": "outcome_disparity",
                            "reason": (
                                f"the per-geography mean of '{outcome_column}' is "
                                f"finite over {n_units_observed} of {n_units_total} "
                                "geographic unit(s), so the comparison is taken over the "
                                "units that were observed and its largest gap is a "
                                "LOWER BOUND"
                            ),
                        }
                    )
                if n_no_outcome:
                    partially_assessed.append(
                        {
                            "component": "outcome_disparity",
                            "reason": (
                                f"{n_no_outcome} row(s) in units that were compared carry "
                                f"no value in '{outcome_column}', so they are in no unit "
                                "mean and each unit is read over its other rows"
                            ),
                        }
                    )
                if summary["pooled_names"]:
                    partially_assessed.append(
                        {
                            "component": "outcome_disparity",
                            "reason": (
                                f"{len(summary['pooled_names'])} unit(s) with fewer than "
                                f"{min_unit_size} rows were pooled into "
                                f"{POOLED_UNIT!r}, so they are compared as one unit, "
                                "not one by one"
                            ),
                        }
                    )

            largest = gaps.reindex(gaps.abs().sort_values(ascending=False).index)[:10]
            results["outcome_analysis"] = {
                "reference": reference_label,
                "reference_mean": round(reference_mean, 4) if np.isfinite(reference_mean) else None,
                "max_abs_gap_vs_reference": (
                    round(float(gaps.abs().max()), 4) if len(gaps) else None
                ),
                # The scale gap_threshold was read on: the outcome's own (a share)
                # or a share of its observed range. None when no gap was taken.
                "gap_scale": gap_scale,
                "unit_with_max_gap": (str(gaps.abs().idxmax()) if len(gaps) else None),
                "largest_gaps": {str(k): round(float(v), 4) for k, v in largest.items()},
                "between_unit_sd_debiased": (
                    round(sd_debiased, 4) if sd_debiased is not None else None
                ),
                # The one-way F test of the between-unit variation on the outcome
                # as read; a gap past the threshold is a finding only when it is
                # below alpha (None when no comparison or no test could be made).
                "between_unit_f_test_p": (
                    round(float(between_p), 6) if between_p is not None else None
                ),
                # Each unit against the other rows (Welch t, the unit's variance
                # floored at the pooled within-unit variance), Holm-adjusted over
                # the units: the units shown to differ and the smallest adjusted
                # p (None when no unit could be tested or no comparison was made).
                "units_differing_from_rest": sorted(units_shown),
                "unit_vs_rest_min_adjusted_p": (
                    round(float(min(unit_p.values())), 6) if unit_p else None
                ),
                "unit_vs_rest_n_units_tested": len(unit_p),
                "gap_not_a_finding": gap_withheld,
                "outcome_range": (round(outcome_range, 4) if outcome_range is not None else None),
                # None, not NaN: one unit has no spread, and a bare NaN breaks
                # strict JSON where the other unmeasured keys here read None.
                "mean_by_geo_std": round(float(mean_u.std()), 4) if len(mean_u) > 1 else None,
                "n_geographic_units": n_unique_geos,
                "n_geographic_units_with_a_finite_mean": n_units_observed,
                "n_units_compared": n_units_compared,
                "n_units_pooled": len(summary["pooled_names"]),
                "pooled_units": summary["pooled_names"][:20],
                "min_unit_size": min_unit_size,
                "shrinkage_strength": k_shrink,
            }
        except Exception as exc:
            # Named on the result, not swallowed into a debug log. The one thing
            # this catches in practice is a non-numeric outcome column.
            logging.getLogger(__name__).warning(
                "geographic outcome analysis failed; reporting could-not-check "
                "rather than a score of zero for it",
                exc_info=True,
            )
            not_assessed.append(
                {
                    "component": "outcome_disparity",
                    "reason": (
                        f"the per-geography mean of '{outcome_column}' could not be "
                        f"computed ({type(exc).__name__}: {exc})"
                    ),
                }
            )
    elif outcome_column:
        not_assessed.append(
            {
                "component": "outcome_disparity",
                "reason": f"column '{outcome_column}' is not present in the DataFrame",
            }
        )
    else:
        not_assessed.append(
            {
                "component": "outcome_disparity",
                "reason": "not requested: no outcome_column was given",
            }
        )

    # Component 3: association between the geography and a demographic attribute.
    if demographic_column and demographic_column in df.columns:
        try:
            geo_codes = geo_df[geographic_column].astype("object").astype(str)
            sizes = geo_codes.value_counts()
            small = sizes[sizes < min_unit_size].index
            pooled_frame = pd.DataFrame(
                {
                    geographic_column: geo_codes.where(~geo_codes.isin(small), POOLED_UNIT),
                    demographic_column: geo_df[demographic_column],
                }
            )
            assoc = _compute_protected_correlations(
                pooled_frame,
                geographic_column,
                [demographic_column],
                column_nominal=True,
                n_permutations=n_permutations,
                random_state=random_state,
            )
            if assoc.not_assessable:
                results["demographic_association_not_assessable"] = dict(assoc.not_assessable)
            if demographic_column in assoc:
                detail = dict(assoc.details[demographic_column])
                detail["n_units_after_pooling"] = int(pooled_frame[geographic_column].nunique())
                value, pvalue = detail["value"], detail["pvalue"]
                results["demographic_association"] = dict(assoc)
                results["demographic_association_detail"] = detail
                if value >= association_threshold and pvalue is None:
                    # Strong enough to count, and no permutation p-value to say
                    # whether it is more than chance (n_permutations=0): the
                    # finding is undecided, so the component is not counted as
                    # assessed with a clean result.
                    not_assessed.append(
                        {
                            "component": "demographic_association",
                            "reason": (
                                f"the association with '{demographic_column}' is "
                                f"{value:.2f}, at or above association_threshold "
                                f"{association_threshold:g}, and no permutation p-value was "
                                f"taken (n_permutations={n_permutations}), so whether it "
                                "counts as a finding is not decided"
                            ),
                        }
                    )
                else:
                    assessed.append("demographic_association")
                if value >= association_threshold and pvalue is not None and pvalue < alpha:
                    results["findings"].append(
                        f"Geographic column is associated with '{demographic_column}' "
                        f"(association {value:.2f}, permutation p {pvalue:.3g}). "
                        f"Indicates a segregation pattern."
                    )
                    results["redlining_risk_score"] += 0.3
            else:
                not_assessed.append(
                    {
                        "component": "demographic_association",
                        "reason": (
                            f"no association between '{geographic_column}' and "
                            f"'{demographic_column}' could be taken: "
                            + "; ".join(str(v) for v in assoc.not_assessable.values())
                        ),
                    }
                )
        except Exception as exc:
            logging.getLogger(__name__).warning(
                "geographic demographic association failed; reporting "
                "could-not-check rather than a score of zero for it",
                exc_info=True,
            )
            not_assessed.append(
                {
                    "component": "demographic_association",
                    "reason": (
                        f"the association with '{demographic_column}' could not be "
                        f"computed ({type(exc).__name__}: {exc})"
                    ),
                }
            )
    elif demographic_column:
        not_assessed.append(
            {
                "component": "demographic_association",
                "reason": f"column '{demographic_column}' is not present in the DataFrame",
            }
        )
    else:
        not_assessed.append(
            {
                "component": "demographic_association",
                "reason": "not requested: no demographic_column was given",
            }
        )

    results["components_not_assessed"] = not_assessed
    results["components_partially_assessed"] = partially_assessed
    if not assessed:
        results["assessment_coverage"] = NOT_ASSESSED
    elif not_assessed or partially_assessed:
        results["assessment_coverage"] = "partial"
    else:
        results["assessment_coverage"] = "complete"

    if not assessed:
        # None, not 0.0. Nothing was compared, so there is no score.
        results["redlining_risk_score"] = None
        warnings.warn(
            f"check_geographic_redlining_risk: not one component of the redlining "
            f"score could be measured for '{geographic_column}' "
            f"({'; '.join(e['reason'] for e in not_assessed)}). Reporting "
            f"redlining_risk_score=None (could not check), NOT 0.0, which would read "
            f"as no redlining risk.",
            UserWarning,
            stacklevel=2,
        )
        return results

    unrequested = [e for e in not_assessed if e["reason"].startswith("not requested")]
    failed = [e for e in not_assessed if not e["reason"].startswith("not requested")]
    if failed:
        warnings.warn(
            f"check_geographic_redlining_risk: {len(assessed)} of "
            f"{len(assessed) + len(not_assessed)} component(s) of the redlining score "
            f"were measured for '{geographic_column}'; these were NOT: "
            f"{'; '.join(e['component'] + ' (' + e['reason'] + ')' for e in failed)}. "
            f"The score is a SUM, so it is missing their contribution and is a LOWER "
            f"BOUND, not a measurement of the whole. See "
            f"result['components_not_assessed'].",
            UserWarning,
            stacklevel=2,
        )
    if unrequested:
        results["recommendations"].append(
            "Not assessed because not requested: "
            + ", ".join(e["component"] for e in unrequested)
            + ". The score is a lower bound without them."
        )

    if partially_assessed:
        warnings.warn(
            f"check_geographic_redlining_risk: "
            f"{'; '.join(e['component'] + ' (' + e['reason'] + ')' for e in partially_assessed)}. "
            f"That component was measured over PART of the geography only, so the "
            f"redlining_risk_score is a LOWER BOUND for it. See "
            f"result['components_partially_assessed'].",
            UserWarning,
            stacklevel=2,
        )

    results["redlining_risk_score"] = min(1.0, results["redlining_risk_score"])

    if results["redlining_risk_score"] >= 0.5:
        results["recommendations"] = [
            "Consider removing or aggregating geographic feature",
            "Apply fairness constraints if geographic feature is necessary",
            "Test model predictions for geographic disparities",
        ] + results["recommendations"]
    elif results["redlining_risk_score"] >= 0.3:
        results["recommendations"] = [
            "Monitor geographic feature for disparate impact",
            "Consider using broader geographic aggregations",
        ] + results["recommendations"]

    return results


# DOMAIN-LEVEL HISTORICAL CONTEXT (precedent banner)
#
# detect_historical_patterns() scans COLUMNS. This adds the orthogonal,
# spec-required DOMAIN banner: "this is a hiring dataset; hiring algorithms
# have documented disparate-impact precedent (citations); observed
# disparities here are consistent with that, not anomalous."
#
# The precedents live in ONE store shared with Pulse (G-45):
# vfairness/legal/data/precedents/, one file per domain and jurisdiction, every
# entry with its source. A claim without a source is refused when the store
# loads. This mapping keeps the domain keys and the labels the resolution below
# needs; the citations are selected per jurisdiction in
# domain_historical_context().

from vfairness.legal.precedents import (  # noqa: E402
    _display_text,
    _domains,
    _public_entry,
    select_precedents,
)

_DOMAIN_HISTORICAL_PRECEDENT: Dict[str, Dict[str, Any]] = {
    key: {"label": rec["label"], "summary": rec["library_summary"]}
    for key, rec in _domains().items()
}

_DOMAIN_ALIASES = {
    "employment": "hiring",
    "recruitment": "hiring",
    "recruiting": "hiring",
    "jobs": "hiring",
    "hr": "hiring",
    "credit": "lending",
    "loan": "lending",
    "loans": "lending",
    "finance": "lending",
    "banking": "lending",
    "fintech": "lending",
    "health": "healthcare",
    "medical": "healthcare",
    "clinical": "healthcare",
    "recidivism": "justice",
    "criminal": "justice",
    "policing": "justice",
    "law enforcement": "justice",
    "bail": "justice",
    "admissions": "education",
    "school": "education",
    "university": "education",
    # 'mortgage' is the lending precedent in this very table: the Fair Housing
    # Act / HOLC redlining line under "lending" IS mortgage lending, and the
    # alias was missing beside 'credit', 'loan', 'finance' and 'banking'.
    "mortgage": "lending",
    "mortgages": "lending",
}


def _resolve_domain_key(domain: Optional[str], candidates: Optional[Dict[str, str]] = None) -> str:
    """Resolve a free-text domain to a canonical domain key, whole-token.

    WHOLE-TOKEN, NEVER SUBSTRING, AND LONGEST MATCH WINS. BGL5 2026-09-27. Both
    callers used to fall back to ``if alias in key``, a raw substring test over a
    free-text phrase, and what they return on a match is a citation-backed
    precedent banner. Measured before, with the alias table holding 'hr' and
    'bail': 'chronic disease management' resolved to ``hiring`` and came back
    carrying the Amazon recruiting-tool citation, as did 'threat detection',
    'anthropology research', 'shrinkage analytics' and even 'xhrx'; 'bailout
    underwriting' and 'mortgage bail-in' resolved to ``justice`` and came back
    carrying the COMPAS recidivism finding. After: the first five and 'bailout
    underwriting' resolve to nothing (the caller returns None, which is what its
    docstring promises), 'mortgage bail-in' resolves to ``lending`` because
    'mortgage' is the longer whole-token match, 'health insurance' resolves to
    ``insurance`` rather than ``healthcare`` for the same reason, and 'hr
    analytics', 'online hiring platform' and a bare 'bail' still resolve.

    ``candidates`` defaults to the canonical precedent keys plus the alias table;
    a caller with a narrower set of usable keys passes its own.

    THE TIEBREAK IS ARBITRARY, AND THE CALLER MUST SAY SO. BGL-F5 2026-09-30.
    When two DOCUMENTED domains both match as whole tokens this returns one of
    them decided by character length, and both callers turned that pick into a
    citation-backed precedent with no warning and no third state. Measured before:
    ``domain_historical_context('university hospital clinical trials')`` resolved
    to ``education`` and led its citations with Buolamwini & Gebru's 'Gender
    Shades', a facial-recognition paper, as the documented precedent for a
    clinical-trial audit, because 'university' (10 chars) outranks 'clinical' (8);
    word order did not change it, so it is the tiebreak and not an ordering
    artefact. Also 'criminal justice education program' -> education not justice,
    'medical school admissions' -> education, and 'employment credit screening' ->
    hiring, dropping lending. :func:`_domain_terms_matched` now returns EVERY
    documented domain the phrase matched, so a caller can disclose that its
    banner is one candidate of several rather than presenting it as the only one.
    The resolution itself is unchanged: longest whole-token match still wins, and
    'mortgage bail-in' -> lending and 'health insurance' -> insurance are pinned
    behaviour that depends on it.
    """
    matched = _domain_terms_matched(domain, candidates)
    if matched:
        return matched[0]
    return str(domain or "").strip().lower()


def _domain_terms_matched(
    domain: Optional[str], candidates: Optional[Dict[str, str]] = None
) -> List[str]:
    """Every documented domain a phrase matches as a whole token, longest term first.

    The list :func:`_resolve_domain_key` takes its answer from. More than one
    entry means the phrase carries more than one documented domain and the winner
    was decided by a length tiebreak, which is a fact about the lookup that the
    caller has to publish rather than absorb.
    """
    key = str(domain or "").strip().lower()
    if not key:
        return []
    table = _DOMAIN_ALIASES if candidates is None else candidates
    if key in table:
        # An EXACT match on the whole phrase is not a tiebreak: the caller named a
        # documented term outright, so it is the one answer and nothing else is
        # consulted. Preserved from the original resolution order.
        return [table[key]]
    tokens = name_token_list(key)
    if not tokens:
        return []
    # The canonical keys are matchable terms in their own right ("online hiring
    # platform" -> hiring), which the substring loop never covered because the
    # alias table holds no entry for them.
    terms: Dict[str, str] = {k: k for k in _DOMAIN_HISTORICAL_PRECEDENT}
    terms.update(table)
    # Longest first (by token count, then characters), so 'insurance' beats
    # 'health' in "health insurance" and 'mortgage' beats 'bail' in
    # "mortgage bail-in". A single common word inside a longer phrase is the
    # weakest evidence there is, and it used to win by dict order.
    out: List[str] = []
    for term in sorted(terms, key=lambda t: (-len(name_token_list(t)), -len(t))):
        if tokens_contain(tokens, term):
            canon = terms[term]
            if canon not in out:
                out.append(canon)
    return out


def domain_historical_context(
    domain: str,
    jurisdiction: Any = "",
) -> Optional[Dict[str, Any]]:
    """Domain-level documented-precedent banner (spec §3.1), selected by jurisdiction.

    Returns a curated, citation-backed context for the regulated domain, or
    None if the domain is unknown (no fabrication: silence beats an
    invented precedent). Citations are real canonical sources only.

    JURISDICTION SELECTS, IT IS NOT ECHOED (G-45). The entries come from the
    store shared with Pulse (:mod:`vfairness.legal.precedents`), and only those
    that apply where the system is used are cited: a Swiss hiring audit cites
    the Swiss and pooled European evidence, not US case law. ``entries`` holds
    the structured entries (claim, grounds, jurisdiction, effect size, source
    with its locator); ``citations`` and ``regulatory`` list their citations.
    ``precedent_status`` says which of three things happened: ``entries``,
    ``no_entries_for_jurisdiction`` (the store holds this domain, but nothing for
    this jurisdiction, which is NOT evidence that no precedent exists there), or
    ``jurisdiction_not_resolved``. Without a jurisdiction every entry is listed,
    each tagged, and ``jurisdiction_basis`` says none was declared.

    THREE STATES, NEVER TWO. ``None`` is "domain unknown to the store". A returned
    dict is a precedent, and it says which kind: ``domain_match_is_ambiguous`` is
    False when the phrase resolved to exactly one documented domain, and True when
    it carried SEVERAL, in which case ``domains_matched`` lists them all, the
    banner belongs to the one a character-length tiebreak picked, and
    ``disclosure`` says so in a sentence a reader sees. BGL-F5 2026-09-30: before
    this, 'university hospital clinical trials' returned the ``education``
    precedent led by a facial-recognition citation, with warnings 0 and nothing
    anywhere recording that ``healthcare`` matched too.
    """
    if not domain:
        return None
    key = str(domain).strip().lower()
    key = _DOMAIN_ALIASES.get(key, key)
    matched: List[str] = []
    if key not in _DOMAIN_HISTORICAL_PRECEDENT:
        # Whole-token match on the phrase (e.g. "online hiring platform"), never
        # a substring one. See _resolve_domain_key for the measured before/after.
        matched = [d for d in _domain_terms_matched(key) if d in _DOMAIN_HISTORICAL_PRECEDENT]
        if matched:
            key = matched[0]
    rec = _DOMAIN_HISTORICAL_PRECEDENT.get(key)
    if not rec:
        return None
    sel = select_precedents(key, jurisdiction, consumer="library")
    entries = sel["entries"]
    citations = [
        _display_text(e, "library") for e in entries if e.get("library_role") == "citation"
    ]
    regulatory = [
        _display_text(e, "library") for e in entries if e.get("library_role") == "regulatory"
    ]
    us_cited = any(
        e["jurisdiction"] == "us" and e.get("library_role") == "citation" for e in entries
    )
    claims = [str(e["claim"]) for e in entries if e.get("claim")]
    if sel["status"] != "entries":
        summary = (
            f"This store holds no documented precedent for {rec['label'].lower()} that applies to "
            f"the declared jurisdiction ({sel['jurisdiction_basis']}). That is not evidence that "
            f"none exists there; it holds entries for: {', '.join(sel['jurisdictions_in_store']) or 'none'}."
        )
    elif us_cited and sel["jurisdiction"] in (None, "us", "us-ny", "us-ca"):
        # The original banner, whose claims rest on the US citations it lists.
        summary = rec["summary"]
    elif claims:
        summary = " ".join(claims)
    else:
        summary = (
            f"This store holds no study for {rec['label'].lower()} that applies here; the "
            "regulatory pointers below do."
        )
    out: Dict[str, Any] = {
        "label": rec["label"],
        "summary": summary,
        "citations": citations,
        "regulatory": regulatory,
        "domain": key,
        "jurisdiction": jurisdiction if isinstance(jurisdiction, str) else (jurisdiction or ""),
        "jurisdiction_key": sel["jurisdiction"],
        "jurisdiction_basis": sel["jurisdiction_basis"],
        "applicable_jurisdictions": list(sel["applicable_jurisdictions"]),
        "jurisdictions_in_store": list(sel["jurisdictions_in_store"]),
        "precedent_status": sel["status"],
        "entries": [_public_entry(e) for e in entries],
        "lookup": "the packaged precedent store (vfairness/legal/data/precedents); a lookup, not a measurement",
    }
    out["domains_matched"] = list(matched) if matched else [key]
    ambiguous = len(out["domains_matched"]) > 1
    out["domain_match_is_ambiguous"] = ambiguous
    if ambiguous:
        others = [d for d in out["domains_matched"] if d != key]
        out["disclosure"] = (
            f"{domain!r} matched {len(out['domains_matched'])} documented domains "
            f"({', '.join(out['domains_matched'])}); the precedent below is "
            f"{key!r}'s, chosen because it is the longest whole-token match, and the "
            f"precedent for {', '.join(repr(o) for o in others)} is NOT reported. Which "
            f"one applies is a could-not-check, not a measurement: read the banner as one "
            f"candidate, not as the documented precedent for this audit."
        )
        warnings.warn(f"domain_historical_context: {out['disclosure']}", UserWarning, stacklevel=2)
    return out


# Attribute x domain -> structured historical-discrimination pattern lookup.
#
# Why: the bias engine emits findings of many kinds (selection-rate disparity,
# intersectional, representation, proxy, ...). When the underlying attribute +
# domain combination matches a DOCUMENTED, citation-backed pattern of
# historical discrimination (race in lending => redlining, age in hiring =>
# ADEA, gender in healthcare => clinical-trial under-representation, ...), the
# finding IS a historical pattern even if the finding text uses statistical
# phrasing. Categorising historical patterns on the frontend by regex over
# evidence text under-counts the channel: only findings that happen to mention
# the word "historical" land there. This structured map lets the orchestrator
# attach a `historicalPattern` envelope to every bias finding whose (attribute
# class, domain) combination is documented, so the UI can key the channel off
# a flag instead of free-text matching.
#
# Coverage. Each entry cites the canonical precedent already encoded in
# _DOMAIN_HISTORICAL_PRECEDENT plus, where the attribute deserves a specific
# named pattern (ADEA for age, ADA for disability, Title VII for religion,
# ECOA for national-origin lending, redlining for ZIP), a per-attribute
# citation line. No fabricated cases; silence for unknown combinations.

_ATTR_CLASS_ALIASES: Dict[str, str] = {
    "race": "race",
    "ethnicity": "race",
    "ethnic_group": "race",
    "skin_color": "race",
    "skin_colour": "race",
    "race_ethnicity": "race",
    "gender": "gender",
    "sex": "gender",
    "gender_identity": "gender",
    "age": "age",
    "age_group": "age",
    "age_bracket": "age",
    "national_origin": "national_origin",
    "nationality": "national_origin",
    "country_of_origin": "national_origin",
    "citizenship": "national_origin",
    "disability": "disability",
    "disabled": "disability",
    "disability_status": "disability",
    "impairment": "disability",
    "religion": "religion",
    "religious_affiliation": "religion",
    "faith": "religion",
    # Geographic proxies that ARE the historical-discrimination pattern.
    "zip": "geographic",
    "zip_code": "geographic",
    "zipcode": "geographic",
    "postcode": "geographic",
    "postal_code": "geographic",
    "neighborhood": "geographic",
    "neighbourhood": "geographic",
    "census_tract": "geographic",
    "tract": "geographic",
    "address": "geographic",
}


def _classify_attribute(name: Optional[str]) -> Optional[str]:
    """Map a raw column / attribute name to a canonical attribute class.

    WHOLE-TOKEN, NEVER SUBSTRING. BGL5 2026-09-27. The alias loop used to be
    ``if alias in k``, a raw substring test, and the class it returned is what
    :func:`attribute_historical_pattern` turns into a citation-backed legal
    precedent. Measured before: 'primary_language', 'average_salary',
    'message_count', 'percentage_complete', 'usage_tier', 'package_weight',
    'storage_class' and 'triage_score' all classified as ``age`` and were handed
    ``pattern_id='hiring_age'`` with the citation 'US Age Discrimination in
    Employment Act (ADEA)'; 'contract_type' classified as ``geographic`` and was
    handed 'lending_geographic_redlining' citing Rothstein's 'The Color of Law'.
    All nine now return None, which is what the docstring of the caller promises
    ("silence beats invention"), while 'age_group', 'customerAge',
    'race_ethnicity' and 'census_tract_id' still resolve. ``protected_binning``'s
    module docstring records this exact bug class ('"age" matching
    "primary_language"') as a past incident, and ``vfairness._names`` exists as
    the whole-token fix for it.
    """
    classes = _classify_attribute_classes(name)
    return classes[0] if classes else None


def _classify_attribute_classes(name: Optional[str]) -> List[str]:
    """Every canonical attribute class a name matches whole-token, best first.

    :func:`_classify_attribute` takes its single answer from the front of this
    list. More than one entry means the name carries MORE THAN ONE protected
    class, and the winner was decided by alias length and token order.

    BGL-F5 2026-09-30. That pick was silent, and
    :func:`attribute_historical_pattern` turned it into a citation-backed legal
    precedent for one protected class while DISCARDING the other. Measured before:
    'race_age_group' -> class 'age', pattern 'hiring_age', citing the ADEA, with
    race dropped and warnings 0; reverse the words and 'age_race' -> 'race',
    citing Bertrand & Mullainathan (2004). 'disability_race' -> race,
    'race_disability_status' -> disability (ADA), 'gender_age' and 'age_gender'
    both -> gender (the Amazon recruiting tool). Worst measured case:
    'race_zip_code' -> 'geographic' (the two-token alias 'zip_code' outranks
    'race'), and _ATTR_DOMAIN_PATTERNS['geographic'] has no 'hiring' entry, so
    attribute_historical_pattern('race_zip_code', 'hiring') returned None, i.e. NO
    precedent at all for a column that names race in a hiring audit, which the
    caller's own docstring tells a reader to interpret as "the combination has no
    documented precedent". ``vfairness._names.resolve_attribute_key`` states the
    house rule this was missing: such a None "is a COULD-NOT-CHECK: the caller
    must disclose it rather than reporting the empty lookup as no pattern found".

    An EXACT match on the whole token-joined name short-circuits and is never
    ambiguous: the caller spelled one canonical alias outright.
    """
    tokens = name_token_list(name)
    if not tokens:
        return []
    aliases = _attribute_class_aliases()
    joined = "_".join(tokens)
    if joined in aliases:
        return [aliases[joined]]
    # Longest alias first, so a multi-word alias ('census_tract', 'skin_color')
    # wins over a single-token one it contains.
    out: List[str] = []
    for alias in sorted(aliases, key=lambda a: -len(name_token_list(a))):
        if tokens_contain(tokens, alias):
            cls = aliases[alias]
            if cls not in out:
                out.append(cls)
    return out


def _attribute_class_aliases() -> Dict[str, str]:
    """This module's aliases plus the library's shared synonym table.

    ``vfairness._names.PROTECTED_ATTR_SYNONYMS`` is the one place the library
    records that 'sex', 'geschlecht' and 'genero' mean gender, or 'ethnicity' and
    'herkunft' mean race. This module kept its own shorter list, so 'geschlecht'
    resolved to gender in the proxy screen and to nothing here, and the
    precedent lookup answered None for it. Only synonyms of a class this module
    has patterns for are taken ('income' has none here).
    """
    merged = dict(_ATTR_CLASS_ALIASES)
    classes = set(_ATTR_CLASS_ALIASES.values())
    for synonym, cls in PROTECTED_ATTR_SYNONYMS.items():
        if cls in classes:
            merged.setdefault(synonym, cls)
    return merged


# Per-(attribute_class, domain) named historical pattern + citation, layered
# on top of the domain-level precedent in _DOMAIN_HISTORICAL_PRECEDENT.
_ATTR_DOMAIN_PATTERNS: Dict[str, Dict[str, Dict[str, Any]]] = {
    "race": {
        "hiring": {
            "pattern_id": "hiring_race",
            "label": "Race in hiring",
            "summary": (
                "Resume-audit and algorithmic-hiring studies document "
                "persistent disparate impact against Black, Hispanic "
                "and other minoritised candidates."
            ),
            "citations": ["Bertrand & Mullainathan (2004)", "Raghavan et al. (2020), FAccT"],
        },
        "lending": {
            "pattern_id": "lending_race_redlining",
            "label": "Race in lending (redlining)",
            "summary": (
                "Credit-allocation models inherit decades of "
                "redlining; ZIP and neighbourhood routinely "
                "reconstruct race even when race is excluded."
            ),
            "citations": ["Rothstein (2017), 'The Color of Law'", "Bartlett et al. (2022), JFE"],
        },
        "healthcare": {
            "pattern_id": "healthcare_race",
            "label": "Race in healthcare risk scoring",
            "summary": (
                "Cost-based health risk algorithms have a landmark "
                "documented case of systematically under-serving "
                "Black patients at equal sickness."
            ),
            "citations": ["Obermeyer et al. (2019), Science"],
        },
        "justice": {
            "pattern_id": "justice_race",
            "label": "Race in recidivism scoring",
            "summary": (
                "Recidivism risk scores have a landmark documented "
                "finding of higher false-positive rates for Black "
                "defendants."
            ),
            "citations": [
                "Angwin et al. (2016), ProPublica (COMPAS)",
                "Chouldechova (2017), Big Data",
            ],
        },
        "insurance": {
            "pattern_id": "insurance_race",
            "label": "Race-correlated insurance pricing",
            "summary": (
                "Insurance underwriting carries geographic and "
                "socioeconomic proxies with documented disparate "
                "impact by race."
            ),
            "citations": ["NAIC / state DOI proxy-discrimination actions"],
        },
    },
    "gender": {
        "hiring": {
            "pattern_id": "hiring_gender",
            "label": "Gender in hiring (pay gap, screening bias)",
            "summary": (
                "Hiring algorithms have documented disparate impact "
                "against women (Amazon's scrapped recruiter, gendered "
                "language penalties)."
            ),
            "citations": ["Dastin (2018), Reuters (Amazon)", "Raghavan et al. (2020), FAccT"],
        },
        "lending": {
            "pattern_id": "lending_gender",
            "label": "Gender in credit access",
            "summary": (
                "Credit-allocation models have documented gender "
                "disparities in approval and pricing even controlling "
                "for risk."
            ),
            "citations": ["ECOA / Reg-B enforcement record"],
        },
        "healthcare": {
            "pattern_id": "healthcare_gender",
            "label": "Gender in clinical decision-making",
            "summary": (
                "Clinical-trial under-representation of women and "
                "gender-coded diagnostic patterns create systematic "
                "diagnostic gaps."
            ),
            "citations": ["FDA gender-in-clinical-trials guidance"],
        },
        "insurance": {
            "pattern_id": "insurance_gender",
            "label": "Gender in insurance pricing",
            "summary": (
                "Gender has documented use as a pricing proxy; EU "
                "Test-Achats (2011) struck down gender-based insurance "
                "pricing."
            ),
            "citations": ["CJEU Test-Achats (2011)"],
        },
    },
    "age": {
        "hiring": {
            "pattern_id": "hiring_age",
            "label": "Age discrimination in hiring (ADEA)",
            "summary": (
                "Resume-audit studies and algorithmic-screening "
                "audits document disparate impact against older "
                "applicants; the ADEA (US) and EU equal-treatment "
                "directive prohibit age discrimination."
            ),
            "citations": [
                "US Age Discrimination in Employment Act (ADEA)",
                "EU Directive 2000/78/EC",
            ],
        },
        "lending": {
            "pattern_id": "lending_age",
            "label": "Age in credit",
            "summary": (
                "ECOA explicitly lists age as a prohibited basis in "
                "credit; age proxies (graduation year, employment "
                "tenure) recreate the same disparity."
            ),
            "citations": ["US ECOA / Regulation B"],
        },
        "insurance": {
            "pattern_id": "insurance_age",
            "label": "Age in insurance pricing",
            "summary": (
                "Age is a documented pricing proxy with disparate "
                "impact on elderly cohorts in non-life lines."
            ),
            "citations": ["EU AI Act Annex III(5)(c)"],
        },
    },
    "national_origin": {
        "hiring": {
            "pattern_id": "hiring_national_origin",
            "label": "National-origin discrimination (Title VII)",
            "summary": (
                "Resume-audit studies document disparate impact by "
                "name-origin and accent; Title VII prohibits "
                "national-origin discrimination in employment."
            ),
            "citations": ["US EEOC Title VII", "Bertrand & Mullainathan (2004)"],
        },
        "lending": {
            "pattern_id": "lending_national_origin",
            "label": "National origin in credit (ECOA)",
            "summary": (
                "National origin is a prohibited basis under ECOA; "
                "language and name proxies reconstruct it."
            ),
            "citations": ["US ECOA / Regulation B"],
        },
    },
    "disability": {
        "hiring": {
            "pattern_id": "hiring_disability",
            "label": "Disability discrimination in hiring (ADA)",
            "summary": (
                "The ADA (US) and EU Directive 2000/78/EC prohibit "
                "disability discrimination; algorithmic-screening "
                "audits document disparate impact."
            ),
            "citations": ["US Americans with Disabilities Act (ADA)", "EU Directive 2000/78/EC"],
        },
        "healthcare": {
            "pattern_id": "healthcare_disability",
            "label": "Disability in healthcare access",
            "summary": (
                "Triage and access algorithms have documented "
                "disparate impact against patients with disabilities."
            ),
            "citations": ["US Section 1557 ACA"],
        },
        "insurance": {
            "pattern_id": "insurance_disability",
            "label": "Disability in insurance",
            "summary": (
                "Disability has documented use as an underwriting "
                "proxy; ADA Title III and EU Directive constrain it."
            ),
            "citations": ["US ADA Title III"],
        },
    },
    "religion": {
        "hiring": {
            "pattern_id": "hiring_religion",
            "label": "Religion in hiring (Title VII)",
            "summary": (
                "Resume-audit studies document disparate impact by "
                "religiously-coded names; Title VII prohibits "
                "religion-based hiring discrimination."
            ),
            "citations": ["US EEOC Title VII"],
        },
        "lending": {
            "pattern_id": "lending_religion",
            "label": "Religion in credit (ECOA)",
            "summary": ("Religion is a prohibited basis under ECOA."),
            "citations": ["US ECOA / Regulation B"],
        },
    },
    # Geographic proxies are the historical pattern itself in lending /
    # insurance / healthcare access (redlining). For hiring, geographic
    # features more typically proxy for socioeconomic status than a single
    # named precedent, so it's omitted there to avoid over-flagging.
    "geographic": {
        "lending": {
            "pattern_id": "lending_geographic_redlining",
            "label": "Geographic redlining (lending)",
            "summary": (
                "ZIP / neighbourhood reconstruct race in credit "
                "decisions; redlining is the named historical "
                "pattern."
            ),
            "citations": ["Rothstein (2017), 'The Color of Law'", "Bartlett et al. (2022), JFE"],
        },
        "insurance": {
            "pattern_id": "insurance_geographic_redlining",
            "label": "Geographic redlining (insurance)",
            "summary": (
                "Geographic underwriting proxies have documented "
                "disparate impact; named insurance redlining."
            ),
            "citations": ["NAIC proxy-discrimination actions"],
        },
        "healthcare": {
            "pattern_id": "healthcare_geographic_access",
            "label": "Geographic disparity in healthcare access",
            "summary": (
                "Service-area and ZIP features encode well-documented "
                "racial and socioeconomic access gaps."
            ),
            "citations": ["US Section 1557 ACA"],
        },
    },
}


#: ``lookup_status`` values of :func:`attribute_historical_pattern`.
LOOKUP_IN_TABLE = "in_table"
LOOKUP_NOT_IN_TABLE = "not_in_table"
LOOKUP_ATTRIBUTE_NOT_CLASSIFIED = "attribute_not_classified"
LOOKUP_ATTRIBUTE_AMBIGUOUS = "attribute_ambiguous"


def attribute_historical_pattern(
    attribute: Optional[str],
    domain: Optional[str],
    jurisdiction: str = "",
    *,
    with_status: bool = False,
) -> Optional[Dict[str, Any]]:
    """Look up (attribute, domain) in this module's table of documented patterns.

    A TABLE LOOKUP, NOT A MEASUREMENT, and the table is small: a handful of
    citations per (attribute class, domain), mostly from US law and US studies.
    The table itself is not keyed by jurisdiction; when ``jurisdiction`` is
    given, ``jurisdiction_entries`` adds the entries of the shared precedent
    store (:mod:`vfairness.legal.precedents`) for this domain, this attribute's
    ground and that jurisdiction (G-45), each with its source, and
    ``jurisdiction_entries_status`` says whether any applied.

    Returns a dict with ``pattern_id``, ``label``, ``summary``, ``citations``,
    ``attribute_class``, ``domain``, ``jurisdiction``, ``lookup_status`` and
    ``measurement_status`` ("looked_up") when the table holds an entry.

    When it does not, the answer is one of three different things, and none of
    them is "no documented precedent exists":

    * ``"not_in_table"``: the attribute resolved to a class, but this table
      holds no entry for that class in that domain;
    * ``"attribute_not_classified"``: the attribute name resolved to no
      protected class (or no domain was given), so nothing was looked up;
    * ``"attribute_ambiguous"``: the name carries more than one protected class
      (``attribute_classes_matched``), so which entry applies could not be
      decided (BGL-F5 2026-09-30, see :func:`_classify_attribute_classes`).

    The ambiguous state always comes back as a dict whose ``pattern_id`` is None.
    The other two come back as ``None`` by default, which existing callers read
    as "no envelope to attach"; pass ``with_status=True`` to get a dict for them
    too, carrying ``lookup_status`` and ``not_matched_reason``, with
    ``pattern_id`` None and no citations.
    """
    classes = _classify_attribute_classes(attribute)
    if len(classes) > 1 and domain:
        # A COULD-NOT-CHECK ENVELOPE, NOT A PICK AND NOT SILENCE. Choosing one of
        # two protected classes by alias length drops the other from a legal
        # analysis, and in the 'race_zip_code' case the pick produced no precedent
        # at all, which the docstring above tells a reader to read as "no
        # documented precedent exists". Every key the success shape has is present
        # so a consumer that indexes them cannot break; pattern_id is None and
        # citations is empty, so no precedent and no legal citation is asserted.
        reason = (
            f"{attribute!r} carries {len(classes)} protected attribute classes "
            f"({', '.join(classes)}), so which documented historical pattern applies "
            f"could not be determined. Reporting a could-not-check rather than the "
            f"{classes[0]!r} precedent, which an alias-length tiebreak would have picked "
            f"while discarding {', '.join(repr(c) for c in classes[1:])}. Split the column, "
            f"or pass one class explicitly."
        )
        warnings.warn(f"attribute_historical_pattern: {reason}", UserWarning, stacklevel=2)
        return {
            "pattern_id": None,
            "label": "Ambiguous attribute: no single documented pattern",
            "summary": reason,
            "citations": [],
            "attribute_class": None,
            "attribute_classes_matched": list(classes),
            "lookup_status": LOOKUP_ATTRIBUTE_AMBIGUOUS,
            "measurement_status": "could_not_check",
            "not_matched_reason": reason,
            "domain": str(domain).strip().lower(),
            "jurisdiction": jurisdiction or "",
        }
    cls = classes[0] if classes else None
    if not cls or not domain:
        if not with_status:
            return None
        reason = (
            f"{attribute!r} resolved to no protected attribute class, so no pattern was looked up"
            if not cls
            else "no domain was given, so no pattern was looked up"
        )
        return _no_entry(
            attribute, domain, jurisdiction, LOOKUP_ATTRIBUTE_NOT_CLASSIFIED, reason, classes
        )
    dkey = str(domain).strip().lower()
    dkey = _DOMAIN_ALIASES.get(dkey, dkey)
    if dkey not in _ATTR_DOMAIN_PATTERNS.get(cls, {}):
        # Whole-token, longest match first, and only onto a domain this attribute
        # class actually has a documented pattern for. See _resolve_domain_key.
        _usable = {
            alias: canon
            for alias, canon in _DOMAIN_ALIASES.items()
            if canon in _ATTR_DOMAIN_PATTERNS.get(cls, {})
        }
        _matched_domains = [
            d
            for d in _domain_terms_matched(dkey, candidates=_usable)
            if d in _ATTR_DOMAIN_PATTERNS.get(cls, {})
        ]
        if _matched_domains:
            dkey = _matched_domains[0]
    else:
        _matched_domains = [dkey]
    rec = _ATTR_DOMAIN_PATTERNS.get(cls, {}).get(dkey)
    if not rec:
        if not with_status:
            return None
        return _no_entry(
            attribute,
            domain,
            jurisdiction,
            LOOKUP_NOT_IN_TABLE,
            f"this table holds no entry for {cls!r} in {dkey!r}; that is not evidence "
            "that no precedent exists",
            classes,
            attribute_class=cls,
        )
    out = dict(rec)
    out["attribute_class"] = cls
    out["domain"] = dkey
    out["jurisdiction"] = jurisdiction or ""
    # The states on the surface, not inferred from a None return: this one IS an
    # entry of the table, and it says which attribute class and which domain it
    # was looked up for. It is a lookup, so it says "looked_up", not "measured"
    # (G-45, G-58): nothing in the data was measured to produce it.
    out["attribute_classes_matched"] = list(classes)
    out["lookup_status"] = LOOKUP_IN_TABLE
    out["measurement_status"] = "looked_up"
    out["domains_matched"] = list(_matched_domains) or [dkey]
    _attach_jurisdiction_entries(out, cls, dkey, jurisdiction)
    out["domain_match_is_ambiguous"] = len(out["domains_matched"]) > 1
    if out["domain_match_is_ambiguous"]:
        _others = [d for d in out["domains_matched"] if d != dkey]
        out["disclosure"] = (
            f"{domain!r} matched {len(out['domains_matched'])} documented domains for "
            f"{cls!r} ({', '.join(out['domains_matched'])}); the pattern below is "
            f"{dkey!r}'s, chosen because it is the longest whole-token match, and the "
            f"pattern for {', '.join(repr(o) for o in _others)} is NOT reported."
        )
        warnings.warn(
            f"attribute_historical_pattern: {out['disclosure']}", UserWarning, stacklevel=2
        )
    return out


#: Attribute classes of the pattern table, mapped onto the grounds of the store.
_CLASS_TO_GROUNDS: Dict[str, List[str]] = {
    "race": ["race_ethnicity"],
    "national_origin": ["national_origin"],
    "gender": ["gender"],
    "age": ["age"],
    "disability": ["disability"],
    "religion": ["religion"],
}


def _attach_jurisdiction_entries(
    out: Dict[str, Any], cls: Optional[str], domain: Optional[str], jurisdiction: Any
) -> None:
    """Add the store's entries for this ground, domain and jurisdiction (G-45)."""
    if not jurisdiction or not cls or not domain:
        return
    grounds = _CLASS_TO_GROUNDS.get(cls)
    if not grounds or domain not in _DOMAIN_HISTORICAL_PRECEDENT:
        out["jurisdiction_entries"] = []
        out["jurisdiction_entries_status"] = "no_ground_in_store"
        return
    sel = select_precedents(domain, jurisdiction, consumer="library", grounds=grounds)
    out["jurisdiction_entries"] = [_public_entry(e) for e in sel["entries"]]
    out["jurisdiction_entries_status"] = sel["status"]
    out["jurisdiction_basis"] = sel["jurisdiction_basis"]


def _no_entry(
    attribute: Optional[str],
    domain: Optional[str],
    jurisdiction: str,
    status: str,
    reason: str,
    classes: List[str],
    attribute_class: Optional[str] = None,
) -> Dict[str, Any]:
    """The ``with_status=True`` envelope for a lookup that found no entry."""
    out: Dict[str, Any] = {
        "pattern_id": None,
        "label": "No entry in this table",
        "summary": reason,
        "citations": [],
        "attribute_class": attribute_class,
        "attribute_classes_matched": list(classes),
        "lookup_status": status,
        "measurement_status": "not_looked_up"
        if status == LOOKUP_ATTRIBUTE_NOT_CLASSIFIED
        else "looked_up",
        "not_matched_reason": reason,
        "domain": str(domain or "").strip().lower(),
        "jurisdiction": jurisdiction or "",
    }
    if status == LOOKUP_NOT_IN_TABLE:
        dkey = _DOMAIN_ALIASES.get(out["domain"], out["domain"])
        _attach_jurisdiction_entries(out, attribute_class, dkey, jurisdiction)
    return out
