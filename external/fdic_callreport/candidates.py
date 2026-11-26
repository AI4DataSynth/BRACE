"""FDIC panel features: the fixed columns, the interbank totals and the ordered candidate list.

This module is the single source of the tables in the feature spec, features_amendment.txt (render_* below write
them); build.py checks that the file on disk contains exactly these renderings before it computes anything. Field
names are those of the BankFind financials definitions (definitions/risview_properties.yaml).

Formula kinds (quarter t, bank i; every sum is over the listed terms, with their signs):
  ratio       S(num) / S(den)                    quarter-end stocks
  flow_ratio  F4(num) / A4(den)                  F4 = sum of the last four quarterly flows, A4 = mean of the stock
                                                 over t-3..t
  flow_share  F4(num) / F4(den)
  growth      S(num)_t / S(num)_(t-4) - 1
  log         log(S(num))                        num > 0, else missing
  log_ratio   log(S(num) / S(den))
  reported    the API's own ratio field, as reported (percent)
A ratio is missing when its denominator is <= 0 or when any term is null in any quarter it needs.
"""
from __future__ import annotations

from dataclasses import dataclass

Terms = tuple[tuple[int, str], ...]


def terms(*fields: str) -> Terms:
    """'+F' / '-F' / 'F' strings to (sign, field) pairs."""
    out = []
    for f in fields:
        sign = -1 if f.startswith("-") else 1
        out.append((sign, f.lstrip("+-")))
    return tuple(out)


@dataclass(frozen=True)
class Candidate:
    cid: str
    kind: str
    num: Terms
    den: Terms
    group: str
    analog: str


def c(cid: str, kind: str, num: tuple[str, ...], den: tuple[str, ...], group: str, analog: str = "") -> Candidate:
    return Candidate(cid, kind, terms(*num), terms(*den), group, analog)


# Income-statement items of the financials endpoint are year-to-date; they enter only through F4 (de-cumulated:
# Q1 flow = YTD Q1, Qk flow = YTD Qk - YTD Q(k-1)).
FLOW_FIELDS = frozenset({
    "NETINC", "INTINC", "EINTEXP", "NIM", "NONII", "NONIX", "ELNATR", "ITAX", "IGLSEC", "PTAXNETINC", "ILNLS", "ISC",
    "ICHBAL", "EDEP", "ESAL", "EPREMAGG", "EAMINTAN", "NTLNLS", "DRLNLS", "CRLNLS", "EQCDIV", "IGLTRAD",
})

# Interbank totals: claims on and liabilities to depository institutions. A null term counts as 0 here (the
# counterparty breakdowns of balances due are collected only from larger filers), and a bank-quarter whose terms
# are all null gets 0.
INTERBANK_ASSETS = terms("CHUS", "CHUSFBK", "CHNUS", "CHNUSFBK", "LNDEPAC", "FREPO")
INTERBANK_LIABILITIES = terms("TRNCBO", "NTRCOMOT", "TRNFC", "NTRFC", "DEPUSBKF", "DEPFBKF", "FREPP")

# The seven fixed columns, in this order, before the 63 selected candidates.
FIXED = (
    ("c1_neg_leverage", "-RBC1AAJ (tier 1 leverage ratio, PCA), the label component c1"),
    ("c2_noncurrent_share", "NCLNLS / LNLSGR, the label component c2"),
    ("c3_nco_4q", "F4(NTLNLS) / A4(LNLSGR), the label component c3"),
    ("c4_neg_roa_4q", "-F4(NETINC) / A4(ASSET), the label component c4"),
    ("log_asset", "log(ASSET)"),
    ("log1p_interbank_assets", "log1p(interbank assets, section 3 of the amendment)"),
    ("log1p_interbank_liabilities", "log1p(interbank liabilities, section 3 of the amendment)"),
)

FUNDING = ("DEP", "FREPP", "OTHBOR", "SUBND")
IB_LIAB = ("DEPI", "FREPP", "OTHBOR", "SUBND")

# Candidate order: first an analog of every AI4Risk feature that has one (in AI4Risk's column order, the analog
# named), then the CAMELS additions (asset quality and loan mix, capital, earnings and efficiency, liquidity and
# funding, securities, other).
CANDIDATES: tuple[Candidate, ...] = (
    c("m_liab_ta", "ratio", ("LIAB",), ("ASSET",), "mirror", "Total_liabilities"),
    c("m_eq_ta", "ratio", ("EQ",), ("ASSET",), "mirror", "Equity"),
    c("m_liquid_ta", "ratio", ("CHBAL", "FREPO", "SC"), ("ASSET",), "mirror", "Liquid_assets"),
    c("m_depst_ta", "ratio", ("DEP", "FREPP"), ("ASSET",), "mirror", "Deposits_and_short-term_funding"),
    c("m_ltfund_ta", "ratio", ("OTHBOR", "-OTBOT1L", "SUBND"), ("ASSET",), "mirror", "Long-term_funding"),
    c("m_roae_4q", "flow_ratio", ("NETINC",), ("EQ",), "mirror", "Return_on_average_equity_(ROAE)"),
    c("m_whole_ta", "ratio", ("FREPP", "OTHBOR", "SUBND"), ("ASSET",), "mirror", "Wholesale_funding"),
    c("m_asset_g", "growth", ("ASSET",), (), "mirror", "Growth_in_total_assets"),
    c("m_res_cov", "ratio", ("LNATRES",), ("LNATRES", "NCLNLS"), "mirror", "Loan_loss_reserves_/_Impaired_loans"),
    c("m_netln_ta", "ratio", ("LNLSNET",), ("ASSET",), "mirror", "Customer_loans_&_advances_/_Total_assets"),
    c("m_unres_eq", "ratio", ("NCLNLS", "-LNATRES"), ("EQ",), "mirror", "Unreserved_impaired_loans_/_Total_equity"),
    c("m_totcap_ta", "ratio", ("RBCT1J", "RBCT2"), ("ASSET",), "mirror", "Total_Capital"),
    c("m_grossln_ta", "ratio", ("LNLSGR",), ("ASSET",), "mirror", "Gross_loans_&_advances_to_customers"),
    c("m_whole_fund", "ratio", ("FREPP", "OTHBOR", "SUBND"), FUNDING, "mirror",
      "Wholesale_funding_/_Total_funding_excluding_derivatives"),
    c("m_ln_ibl", "ratio", ("LNLSNET",), FUNDING, "mirror",
      "Loans_&_advances_to_customers_/_Total_deposits_&_other_interest-bearing_liabilities"),
    c("m_afs_ta", "ratio", ("SCAF",), ("ASSET",), "mirror", "Financial_assets:_Available_for_sale_(AFS)"),
    c("m_earn_ta", "ratio", ("ERNAST",), ("ASSET",), "mirror", "Total_Earning_Assets"),
    c("m_t1rwa", "reported", ("RBC1RWAJ",), (), "mirror", "Tier_1_Ratio"),
    c("m_intexp_4q", "flow_ratio", ("EINTEXP",), ("ASSET",), "mirror", "Interest_Expense"),
    c("m_depexp_4q", "flow_ratio", ("EDEP",), ("ASSET",), "mirror", "Interest_expense_on_customer_deposits"),
    c("m_intexp_ibl", "flow_ratio", ("EINTEXP",), IB_LIAB, "mirror",
      "Interest_expense_/_average_interest_bearing_liabilities"),
    c("m_depexp_dep", "flow_ratio", ("EDEP",), ("DEP",), "mirror",
      "Interest_expense_on_customer_deposits_/_Average_customer_deposits"),
    c("m_totrwa", "reported", ("RBCRWAJ",), (), "mirror", "Total_capital_adequacy_ratio"),
    c("m_intinc_ea", "flow_ratio", ("INTINC",), ("ERNAST",), "mirror",
      "Interest_income_/_average_interest_earning_assets"),
    c("m_ibal_4q", "flow_ratio", ("ICHBAL",), ("ASSET",), "mirror",
      "Interest_income_on_bank_loans_(including_central_banks)"),
    c("m_othexp_4q", "flow_ratio", ("NONIX", "-ESAL", "-EPREMAGG"), ("ASSET",), "mirror",
      "Other_administrative_expenses"),
    c("m_lnyield", "flow_ratio", ("ILNLS",), ("LNLSGR",), "mirror",
      "Interest_income_on_loans_/_Average_gross_customer_loans_&_advances"),
    c("m_othint_4q", "flow_ratio", ("INTINC", "-ILNLS", "-ISC"), ("ASSET",), "mirror", "Other_interest_income"),
    c("m_taxrate", "flow_share", ("ITAX",), ("NETINC", "ITAX"), "mirror", "Effective_tax_rate"),
    c("m_trade_4q", "flow_ratio", ("IGLTRAD",), ("ASSET",), "mirror",
      "Total_net_trading_income_(losses)_and_fair_value_(FV)_gains_(losses)"),
    c("m_sav_ta", "ratio", ("NTRSMMDA", "NTRSOTH"), ("ASSET",), "mirror", "Savings_deposits"),
    c("m_eq_rwa", "ratio", ("EQ",), ("RWAJT",), "mirror", "Total_equity_/_Risk-weighted_assets_(RWAs)"),
    c("m_netln_g", "growth", ("LNLSNET",), (), "mirror", "Growth_in_net_customer_loans_&_advances"),
    c("m_secgain_4q", "flow_ratio", ("IGLSEC",), ("ASSET",), "mirror",
      "Net_gains_(losses)_on_other_securities_(including_FV_through_OCI)"),
    c("m_dep_fund", "ratio", ("DEP",), FUNDING, "mirror", "Customer_deposits_/_Total_funding_excluding_derivatives"),
    c("m_oprev_4q", "flow_ratio", ("NIM", "NONII", "-ELNATR"), ("ASSET",), "mirror",
      "Operating_revenue_after_impairments"),
    c("m_nii_4q", "flow_ratio", ("NIM",), ("ASSET",), "mirror", "Net_interest_income_(expenses)_/_Average_total_assets"),
    c("m_npa_ln", "ratio", ("NCLNLS", "ORE"), ("LNLSGR", "ORE"), "mirror",
      "Impaired_loans_+_foreclosed_assets_/_gross_customer_loans_&_advances_+_foreclosed_assets"),
    c("m_htm_ta", "ratio", ("SCHA",), ("ASSET",), "mirror", "Financial_assets:_Held_to_maturity_(HTM)"),
    c("m_rwa_ta", "ratio", ("RWAJT",), ("ASSET",), "mirror", "Risk_weighted_asset_intensity_(RWA_/_Total_Assets)"),
    c("m_minrisk_ta", "ratio", ("CHBAL", "SCUST", "SCAGE"), ("ASSET",), "mirror", "Minimum_risk_assets"),
    c("m_ln_dep", "ratio", ("LNLSGR",), ("DEP",), "mirror", "Gross_loans_&_advances_to_customers_/_Customer_deposits"),
    c("m_emp_log", "log", ("NUMEMP",), (), "mirror", "Number_of_employees"),
    c("m_nim_ea", "flow_ratio", ("NIM",), ("ERNAST",), "mirror",
      "Net_interest_margin_(average_interest_earning_assets)"),
    c("m_ln_depst", "ratio", ("LNLSNET",), ("DEP", "FREPP"), "mirror",
      "Loans_&_advances_to_customers_/_Deposits_&_short-term_funding"),
    c("m_lninc_4q", "flow_ratio", ("ILNLS",), ("ASSET",), "mirror", "Interest_income_on_customer_loans_&_advances"),
    c("m_othearn_ta", "ratio", ("ERNAST", "-LNLSNET"), ("ASSET",), "mirror", "Total_other_earning_assets"),
    c("m_eq_liab", "ratio", ("EQ",), ("LIAB",), "mirror",
      "Total_equity_/_Total_liabilities_excluding_hybrid_capital_and_subordinated_liabilities"),
    c("m_capf_ta", "ratio", ("EQ", "SUBND"), ("ASSET",), "mirror", "Capital_funds_/_Total_assets"),
    c("m_grossln_g", "growth", ("LNLSGR",), (), "mirror", "Growth_in_gross_customer_loans_&advances"),
    c("m_capf_ln", "ratio", ("EQ", "SUBND"), ("LNLSNET",), "mirror", "Capital_funds_/_Net_loans_&_advances_to_customers"),
    c("m_time_ta", "ratio", ("NTRTIME",), ("ASSET",), "mirror", "Time_deposits"),
    c("m_nonii_share", "flow_share", ("NONII",), ("NIM", "NONII"), "mirror", "Non-interest_income_/_Operating_revenues"),
    # CAMELS additions: asset quality and credit concentration
    c("a_pd30_ln", "ratio", ("P3LNLS",), ("LNLSGR",), "asset quality"),
    c("a_pd90_ln", "ratio", ("P9LNLS",), ("LNLSGR",), "asset quality"),
    c("a_nonacc_ln", "ratio", ("NALNLS",), ("LNLSGR",), "asset quality"),
    c("a_ore_ta", "ratio", ("ORE",), ("ASSET",), "asset quality"),
    c("a_res_ln", "ratio", ("LNATRES",), ("LNLSGR",), "asset quality"),
    c("a_prov_4q", "flow_ratio", ("ELNATR",), ("LNLSGR",), "asset quality"),
    c("a_chgoff_4q", "flow_ratio", ("DRLNLS",), ("LNLSGR",), "asset quality"),
    c("a_recov_4q", "flow_ratio", ("CRLNLS",), ("LNLSGR",), "asset quality"),
    c("a_ncre_re", "ratio", ("NCRE",), ("LNRE",), "asset quality"),
    c("a_prov_nco", "flow_share", ("ELNATR",), ("NTLNLS",), "asset quality"),
    c("l_re_ln", "ratio", ("LNRE",), ("LNLSGR",), "loan mix"),
    c("l_constr_ln", "ratio", ("LNRECONS",), ("LNLSGR",), "loan mix"),
    c("l_multi_ln", "ratio", ("LNREMULT",), ("LNLSGR",), "loan mix"),
    c("l_resi_ln", "ratio", ("LNRERES",), ("LNLSGR",), "loan mix"),
    c("l_nonres_ln", "ratio", ("LNRENRES",), ("LNLSGR",), "loan mix"),
    c("l_farmre_ln", "ratio", ("LNREAG",), ("LNLSGR",), "loan mix"),
    c("l_ci_ln", "ratio", ("LNCI",), ("LNLSGR",), "loan mix"),
    c("l_consumer_ln", "ratio", ("LNCON",), ("LNLSGR",), "loan mix"),
    c("l_agri_ln", "ratio", ("LNAG",), ("LNLSGR",), "loan mix"),
    c("l_card_ln", "ratio", ("LNCRCD",), ("LNLSGR",), "loan mix"),
    c("l_muni_ln", "ratio", ("LNMUNI",), ("LNLSGR",), "loan mix"),
    c("l_other_ln", "ratio", ("LNOTHER",), ("LNLSGR",), "loan mix"),
    c("l_constr_g", "growth", ("LNRECONS",), (), "loan mix"),
    c("l_hfs_ta", "ratio", ("LNLSSALE",), ("ASSET",), "loan mix"),
    c("l_unused_ta", "ratio", ("UC",), ("ASSET",), "loan mix"),
    # capital
    c("k_pref_eq", "ratio", ("EQPP",), ("EQ",), "capital"),
    c("k_intan_ta", "ratio", ("INTAN",), ("ASSET",), "capital"),
    c("k_div_4q", "flow_ratio", ("EQCDIV",), ("ASSET",), "capital"),
    c("k_eq_g", "growth", ("EQ",), (), "capital"),
    c("k_sub_ta", "ratio", ("SUBND",), ("ASSET",), "capital"),
    # earnings and efficiency
    c("e_eff", "flow_share", ("NONIX",), ("NIM", "NONII"), "earnings"),
    c("e_nonix_4q", "flow_ratio", ("NONIX",), ("ASSET",), "earnings"),
    c("e_sal_4q", "flow_ratio", ("ESAL",), ("ASSET",), "earnings"),
    c("e_prem_4q", "flow_ratio", ("EPREMAGG",), ("ASSET",), "earnings"),
    c("e_nonii_4q", "flow_ratio", ("NONII",), ("ASSET",), "earnings"),
    c("e_ptax_4q", "flow_ratio", ("PTAXNETINC",), ("ASSET",), "earnings"),
    c("e_prov_nii", "flow_share", ("ELNATR",), ("NIM",), "earnings"),
    c("e_secyield", "flow_ratio", ("ISC",), ("SC",), "earnings"),
    c("e_cof", "flow_ratio", ("EINTEXP",), FUNDING, "earnings"),
    c("e_amort_4q", "flow_ratio", ("EAMINTAN",), ("ASSET",), "earnings"),
    c("e_tax_4q", "flow_ratio", ("ITAX",), ("ASSET",), "earnings"),
    c("e_asset_emp", "log_ratio", ("ASSET",), ("NUMEMP",), "earnings"),
    # liquidity and funding
    c("f_bro_dep", "ratio", ("BRO",), ("DEP",), "funding"),
    c("f_core_ta", "ratio", ("COREDEP",), ("ASSET",), "funding"),
    c("f_vol_ta", "ratio", ("VOLIAB",), ("ASSET",), "funding"),
    c("f_nib_dep", "ratio", ("DEPNI",), ("DEP",), "funding"),
    c("f_trn_dep", "ratio", ("TRN",), ("DEP",), "funding"),
    c("f_jumbo_dep", "ratio", ("NTRTMLG",), ("DEP",), "funding"),
    c("f_fhlb_ta", "ratio", ("OTHBFHLB",), ("ASSET",), "funding"),
    c("f_unins_dep", "ratio", ("DEPUNA",), ("DEP",), "funding"),
    c("f_cash_ta", "ratio", ("CHBAL",), ("ASSET",), "funding"),
    c("f_sc_ta", "ratio", ("SC",), ("ASSET",), "funding"),
    c("f_frepo_ta", "ratio", ("FREPO",), ("ASSET",), "funding"),
    c("f_frepp_ta", "ratio", ("FREPP",), ("ASSET",), "funding"),
    c("f_othbor_ta", "ratio", ("OTHBOR",), ("ASSET",), "funding"),
    c("f_dep_g", "growth", ("DEP",), (), "funding"),
    c("f_core_g", "growth", ("COREDEP",), (), "funding"),
    c("f_ltasset_ta", "ratio", ("ASSTLT",), ("ASSET",), "funding"),
    # securities
    c("s_ust_ta", "ratio", ("SCUST",), ("ASSET",), "securities"),
    c("s_agency_ta", "ratio", ("SCAGE",), ("ASSET",), "securities"),
    c("s_muni_ta", "ratio", ("SCMUNI",), ("ASSET",), "securities"),
    c("s_mbs_ta", "ratio", ("SCMTGBK",), ("ASSET",), "securities"),
    c("s_trading_ta", "ratio", ("TRADE",), ("ASSET",), "securities"),
    # other
    c("o_offices_log", "log", ("OFFDOM",), (), "other"),
    c("o_premises_ta", "ratio", ("BKPREM",), ("ASSET",), "other"),
    c("o_othliab_ta", "ratio", ("ALLOTHL",), ("ASSET",), "other"),
    c("o_ibbal_ta", "ratio", ("CHBALI",), ("ASSET",), "other"),
)

LABEL_FIELDS = ("RBC1AAJ", "NCLNLS", "LNLSGR", "NTLNLS", "NETINC", "ASSET")
PANEL_FIELDS = ("CERT", "REPDTE", "FORMTFR")


def fields_needed() -> tuple[str, ...]:
    """Every financials field the build reads, sorted (the pull requests exactly these)."""
    names = set(LABEL_FIELDS) | set(PANEL_FIELDS)
    names |= {f for _, f in INTERBANK_ASSETS} | {f for _, f in INTERBANK_LIABILITIES}
    for cand in CANDIDATES:
        names |= {f for _, f in cand.num} | {f for _, f in cand.den}
    return tuple(sorted(names))


def _sum(t: Terms) -> str:
    parts = []
    for i, (sign, f) in enumerate(t):
        if i == 0:
            parts.append(f if sign > 0 else f"-{f}")
        else:
            parts.append(f"{'+' if sign > 0 else '-'} {f}")
    return " ".join(parts)


def formula(cand: Candidate) -> str:
    n, d = _sum(cand.num), _sum(cand.den)
    return {
        "ratio": f"({n}) / ({d})",
        "flow_ratio": f"F4({n}) / A4({d})",
        "flow_share": f"F4({n}) / F4({d})",
        "growth": f"{n}_t / {n}_(t-4) - 1",
        "log": f"log({n})",
        "log_ratio": f"log(({n}) / ({d}))",
        "reported": f"{n} as reported",
    }[cand.kind]


def render_candidates() -> str:
    """The candidate table of the feature spec, one line per candidate, in list order."""
    lines = []
    for i, cand in enumerate(CANDIDATES, 1):
        tail = f"  [AI4Risk: {cand.analog}]" if cand.analog else ""
        lines.append(f"{i:3d}. {cand.cid:<14s} {cand.group:<13s} {formula(cand)}{tail}")
    return "\n".join(lines)


def render_interbank() -> str:
    return (f"  interbank assets      = {_sum(INTERBANK_ASSETS)}\n"
            f"  interbank liabilities = {_sum(INTERBANK_LIABILITIES)}")


def render_fixed() -> str:
    return "\n".join(f"  {i}. {name:<28s} {desc}" for i, (name, desc) in enumerate(FIXED, 1))


def check_registry() -> None:
    """Fail fast on a malformed list: unique ids, known kinds, flows only inside F4, stocks never inside F4."""
    ids = [cand.cid for cand in CANDIDATES]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate candidate id")
    kinds = {"ratio", "flow_ratio", "flow_share", "growth", "log", "log_ratio", "reported"}
    for cand in CANDIDATES:
        if cand.kind not in kinds:
            raise ValueError(f"{cand.cid}: unknown kind {cand.kind}")
        num_fields = {f for _, f in cand.num}
        den_fields = {f for _, f in cand.den}
        if cand.kind in ("flow_ratio", "flow_share") and not num_fields <= FLOW_FIELDS:
            raise ValueError(f"{cand.cid}: a non-flow field inside F4")
        if cand.kind == "flow_share" and not den_fields <= FLOW_FIELDS:
            raise ValueError(f"{cand.cid}: a non-flow field inside F4 (denominator)")
        if cand.kind in ("ratio", "growth", "log", "log_ratio", "reported") and num_fields & FLOW_FIELDS:
            raise ValueError(f"{cand.cid}: a year-to-date flow used as a stock")
        if cand.kind in ("ratio", "flow_ratio", "log_ratio") and den_fields & FLOW_FIELDS:
            raise ValueError(f"{cand.cid}: a year-to-date flow used as a stock denominator")
        if cand.kind in ("ratio", "flow_ratio", "flow_share", "log_ratio") and not cand.den:
            raise ValueError(f"{cand.cid}: missing denominator")


check_registry()
