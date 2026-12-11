"""Generate reproducible, fictional longitudinal metastatic breast cancer cohorts."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
DATA=ROOT/"data"/"synth_mbc"
ART=ROOT/"artifacts"/"onco-transition-v1"
NUM=("age","line_days","metastatic_days","sites","ecog","ecog_change","toxicity","marker_change",
     "albumin","haemoglobin","hospitalizations","severity")
CAT={"subtype":("HR+/HER2-","HER2+","Triple negative"),"response":("CR","PR","SD","PD"),
     "previous_response":("CR","PR","SD","PD"),"liver":("No","Yes"),"bone":("No","Yes"),
     "regimen":("Endocrine","Endocrine + CDK4/6","HER2-directed","Chemotherapy","Chemo + immunotherapy")}
GRID=np.arange(10,91,10)
HORIZONS=(30,60,90)
NOTICE="Synthetic research demonstration. No clinical validation. Second-line initiation is not synonymous with treatment failure."
DEMO={"age":58,"line_days":272,"metastatic_days":294,"sites":2,"ecog":2,"ecog_change":None,
      "toxicity":2,"marker_change":None,"albumin":None,"haemoglobin":None,"hospitalizations":None,
      "severity":None,"subtype":"HR+/HER2-","response":"PD","previous_response":None,
      "liver":"Yes","bone":"Yes","regimen":"Endocrine + CDK4/6"}
SOURCE=ROOT/"transition_literature.json"


def dates(day):
    return pd.Timestamp("2000-01-01")+pd.to_timedelta(day,unit="D")


def generate(n,seed,stress=False,raw=True):
    g=np.random.default_rng(seed)
    pid=np.array([f"SYNTH-{'STRESS' if stress else 'MBC'}-{i+1:05}" for i in range(n)])
    p=np.array([13656,4017,2963])/20636
    sub=g.choice(3,n,p=p if not stress else [.58,.20,.22])
    sex=np.where(g.random(n)<.012,"M","F")
    age=np.clip(g.normal(60-2*(sub==2),12,n),22,92).round().astype(int)
    bmi=np.clip(g.normal(26,5,n),16,49)
    com=g.poisson(np.clip((age-35)/48,.07,2.2))
    latent=g.normal(0,1,n)
    era=g.choice([0,1,2],n,p=([.42,.34,.24] if not stress else [.15,.30,.55]))
    start=g.integers(0,1100,n)+np.choose(era,[3652,5844,8035])
    diagnosis_to_line=g.integers(2,50,n)
    de_novo=g.random(n)<.30
    original_date=start-diagnosis_to_line-np.where(de_novo,0,g.integers(180,3100,n))
    metastatic=start-diagnosis_to_line
    sigmoid=lambda v:1/(1+np.exp(-v))
    site_names=("bone","liver","lung","brain","other")
    sites=(g.random((n,5))<sigmoid(np.array([.6,-.7,-.95,-2.65,-1.28])+latent[:,None]*.41
                +(sub[:,None]==2)*np.array([-.65,.30,.40,.38,.05])+(sub[:,None]==1)*np.array([-.3,.25,.15,.4,0])))
    sites[~sites.any(1),0]=True
    burden=sites.sum(1)
    reg_index=np.where(sub==0,np.where((era>0)&(g.random(n)<.76),1,0),
                       np.where(sub==1,2,np.where((era==2)&(g.random(n)<.21),4,3)))
    urgent=(sub==0)&sites[:,1]&(g.random(n)<.18)
    reg_index[urgent]=3
    reg=np.array(CAT["regimen"])[reg_index]
    benefit=np.where(reg_index==1,1.13,1.)
    frailty=np.exp(.22*latent+.11*(burden-2)+.11*com)
    prog=np.maximum(7,(g.weibull(1.26,n)*np.choose(sub,[390,410,211])*benefit/frailty)).astype(int)
    death=np.maximum(16,(g.weibull(1.32,n)*np.choose(sub,[1550,1810,797])/frailty/np.exp((age-60)*.018))).astype(int)
    stop_loss=np.maximum(20,(g.exponential(2200 if not stress else 1040,n)+22)).astype(int)
    admin=g.integers(350,1701,n)
    observed=np.minimum(stop_loss,admin)
    switch=np.full(n,100000,dtype=int)
    switch_reason=np.full(n,"None",dtype="<U32")
    last_hold=np.full(n,-10000,dtype=int)
    month_starts=np.arange(0,1471,15)
    visit_days=np.arange(30,1471,30)
    target=g.choice([30,60,90,120,180,270,360,540,720],n,p=[.10,.12,.13,.11,.15,.15,.11,.08,.05])
    previous={"response":np.full(n,"SD"),"ecog":np.zeros(n),"marker":np.full(n,np.nan)}
    frames={key:[] for key in ["oncology_assessments","laboratory_results","adverse_events","prediction_landmarks"]}
    labs0=g.lognormal(3.60+.20*latent+.16*burden,.56,n)
    missing_rate=.16 if not stress else .30
    for d in month_starts:
        active=(switch>d)&(death>d)
        pd_now=prog<=d
        ecog=np.clip(np.floor(.45+.24*latent+.24*com+.26*(burden-1)+.68*pd_now+
                              .18*(age>69)+g.normal(0,.56,n)),0,4).astype(int)
        toxicity=np.clip(np.floor(.70+.49*np.isin(reg_index,[2,3,4])+.21*latent+
                                  .14*com+g.normal(0,.78,n)),0,3).astype(int)
        interruption=active&(g.random(n)<(.018+.065*toxicity))
        last_hold[interruption]=d
        response=np.where(pd_now,"PD",np.where(g.random(n)<.26,"PR",
                          np.where(g.random(n)<.07,"CR","SD")))
        severity=np.clip(.7+.47*ecog+.35*pd_now+.11*toxicity+g.normal(0,.45,n),0,4)
        utilization=g.poisson(.025+.055*ecog+.08*pd_now)
        hospital=np.clip(utilization,0,5)
        # The history is sampled before the next transition interval.
        if d in visit_days:
            marker=labs0*np.exp(np.minimum(1.6,(d-prog).clip(0)*.0038)-np.minimum(d,prog)*.00063
                                +g.normal(0,.16,n))
            marker[g.random(n)<missing_rate]=np.nan
            albumin=np.clip(43-1.4*ecog-.75*burden+g.normal(0,3.4,n),18,54)
            hgb=np.clip(13.4-.55*ecog-.33*toxicity+g.normal(0,1.3,n),6,18)
            albumin[g.random(n)<missing_rate*.54]=np.nan
            hgb[g.random(n)<missing_rate*.46]=np.nan
            supported=active&(observed>=d)
            frame=pd.DataFrame({"patient_id":pid,"landmark_day":d,"landmark_date":dates(start+d),
                  "age":age,"line_days":d,"metastatic_days":d+diagnosis_to_line,"sites":burden,
                  "ecog":ecog,"ecog_change":ecog-previous["ecog"],"toxicity":toxicity,
                  "marker_change":marker/previous["marker"]-1,"albumin":albumin,"haemoglobin":hgb,
                  "hospitalizations":hospital,"severity":severity,"subtype":np.array(CAT["subtype"])[sub],
                  "response":response,"previous_response":previous["response"],
                  "liver":np.where(sites[:,1],"Yes","No"),"bone":np.where(sites[:,0],"Yes","No"),"regimen":reg})
            frames["prediction_landmarks"].append(frame[supported&(target==d)].copy())
            if raw and supported.any():
                snapshot=frame.loc[supported,["patient_id","landmark_date","ecog","response","severity",
                                       "toxicity","sites","hospitalizations"]].copy()
                snapshot["treatment_interruption_last_30d"]=(d-last_hold[supported]<=30)
                frames["oncology_assessments"].append(snapshot)
                lab=pd.DataFrame({"patient_id":pid[supported],"measured_date":dates(start[supported]+d),
                    "CA15_3_U_mL":marker[supported],"CEA_ng_mL":g.lognormal(1.2,.8,int(supported.sum())),
                    "haemoglobin_g_dL":hgb[supported],"albumin_g_L":albumin[supported],
                    "white_count_1e9_L":np.clip(g.normal(6.4,.9,n)-.34*toxicity,1,18)[supported],
                    "platelets_1e9_L":np.clip(g.normal(243,51,n)-6*toxicity,35,600)[supported],
                    "creatinine_umol_L":np.clip(g.normal(72,16,n)+5*com,35,220)[supported],
                    "AST_U_L":g.lognormal(3.1+.22*sites[:,1],.37,n)[supported],
                    "ALT_U_L":g.lognormal(3+.24*sites[:,1],.38,n)[supported],
                    "bilirubin_umol_L":g.lognormal(2.05+.22*sites[:,1],.36,n)[supported]})
                frames["laboratory_results"].append(lab)
            # Consume the same modelling draws across all saved output modes.
            previous={"response":response,"ecog":ecog,"marker":marker}
        if raw and interruption.any():
            frames["adverse_events"].append(pd.DataFrame({"patient_id":pid[interruption],
                "event_date":dates(start[interruption]+d),"toxicity":toxicity[interruption],
                "event":"Simulated adverse effects with temporary interruption","line":1}))
        hazard=.008*np.exp(.32*latent+.14*ecog+.18*toxicity+.17*(burden-2))
        hazard+=pd_now*(.19 if not stress else .131)*np.exp(.19*ecog-.18*(d-last_hold<30)+.24*latent)
        draw=g.random(n)<np.minimum(hazard,.67)
        when=d+g.integers(1,16,n)
        transitions=active&draw&(when<death)
        switch[transitions]=when[transitions]
        switch_reason[transitions]=np.where(pd_now[transitions],"Recorded progression",
                                           np.where(toxicity[transitions]>=2,"Adverse effects","Other clinical decision"))
    result=pd.concat(frames["prediction_landmarks"],ignore_index=True)
    index=pd.Index(pid).get_indexer(result.patient_id)
    d=result.landmark_day.to_numpy()
    elapsed=np.minimum.reduce([switch[index],death[index],observed[index],d+90])-d
    event=np.select([(switch[index]-d==elapsed)&(switch[index]<=observed[index]),
                     (death[index]-d==elapsed)&(death[index]<=observed[index])],[1,2],0)
    result["time"]=elapsed
    result["event"]=event
    result["outcome"]=np.select([event==1,event==2,elapsed==90],
                                ["second_line","competing_death","negative"],"censored")
    assert result.patient_id.is_unique and (elapsed>=0).all()
    assert (d<switch[index]).all() and (d<death[index]).all() and (d<=observed[index]).all()
    assert ((event==0)&(elapsed<90)).sum()==(result.outcome=="censored").sum()
    output=DATA/"processed"/("stress_test_dataset.parquet" if stress else "model_training_dataset.parquet")
    result.to_parquet(output,index=False)
    result.to_csv(output.with_suffix(".csv"),index=False)
    if raw:
        first_end=np.minimum.reduce([switch,death,observed])
        seen_switch=(switch<death)&(switch<=observed)
        second_end=np.minimum(death,observed)
        third_start=switch+g.integers(25,395,n)
        seen_third=seen_switch&(third_start<second_end)
        classes={name:("Endocrine therapy + CDK4/6 inhibitor" if "CDK4/6" in name else name)
                 for name in CAT["regimen"]}
        line0=pd.DataFrame({"patient_id":pid,"line":1,"regimen":reg,"start_date":dates(start),
            "end_date":dates(first_end+start),"duration_days":first_end,"reason":np.where(seen_switch,switch_reason,
            np.where(death<=observed,"Death","Observation ended"))})
        second_reg=np.choose(sub,["Alternative endocrine or chemotherapy","Alternative HER2-directed","Alternative chemotherapy"])
        line2=pd.DataFrame({"patient_id":pid[seen_switch],"line":2,"regimen":second_reg[seen_switch],
            "start_date":dates((start+switch)[seen_switch]),
            "end_date":dates((start+np.where(seen_third,third_start,second_end))[seen_switch]),
            "duration_days":(np.where(seen_third,third_start,second_end)-switch)[seen_switch],"reason":"Second-line initiation"})
        line3=pd.DataFrame({"patient_id":pid[seen_third],"line":3,"regimen":"Subsequent systemic therapy",
            "start_date":dates((start+third_start)[seen_third]),"end_date":dates((start+second_end)[seen_third]),
            "duration_days":(second_end-third_start)[seen_third],"reason":"Subsequent line"})
        population={"patients":pd.DataFrame({"patient_id":pid,"fictional":True,"age":age,"sex":sex,"BMI":bmi,
                 "postmenopausal":(age+g.normal(0,3,n)>51)&(sex=="F"),"comorbidity_count":com,
                 "diagnosis_date":dates(original_date),"metastatic_diagnosis_date":dates(metastatic),
                 "diagnosis_era":np.choose(era,["2010–2015","2016–2021","2022+"])}),
             "cancer_characteristics":pd.DataFrame({"patient_id":pid,"histology":np.where(g.random(n)<.83,"Ductal","Other"),
                 "grade":np.clip(np.round(2.1+.43*(sub==2)+g.normal(0,.55,n)),1,3).astype(int),
                 "ER":(sub==0)|((sub==1)&(g.random(n)<.49)),"PR":(sub!=2)&(g.random(n)<.57),
                 "HER2":sub==1,"subtype":np.array(CAT["subtype"])[sub],"de_novo":de_novo,"site_count":burden}),
             "metastatic_sites":pd.DataFrame({"patient_id":pid,**dict(zip(site_names,sites.T))}),
             "treatment_regimens":pd.DataFrame({"regimen":list(classes),"drug_class":list(classes.values())}),
             "treatment_lines":pd.concat((line0,line2,line3),ignore_index=True),
             "outcomes":pd.DataFrame({"patient_id":pid,
                 "second_line_start":dates(start+switch.clip(max=1471)).where(seen_switch),
                 "death_date":dates(start+death).where(death<=observed),
                 "last_confirmed_treatment":dates(start+np.minimum(death,observed)),
                 "last_assessment":pd.Series(dates(start+(np.minimum.reduce([switch-1,death-1,observed,np.full(n,1470)])//30)*30)).where(np.minimum.reduce([switch-1,death-1,observed])>=30),
                 "progression_date":dates(start+prog).where(prog<=np.minimum(death,observed)),
                 "censor_reason":np.where(death<=observed,"Observed death",np.where(stop_loss<admin,"Loss to follow-up","Administrative"))}),
             **{key:pd.concat(pieces,ignore_index=True) for key,pieces in frames.items() if key!="prediction_landmarks"},
             "prediction_landmarks":result}
        for name, table in population.items():
            table.to_csv(DATA/"raw"/(name+".csv"),index=False)
        clinical={"age_median":float(np.median(age)),
                  "subtype":pd.Series(np.array(CAT["subtype"])[sub]).value_counts().to_dict(),
                  "metastatic_sites":dict(zip(site_names,sites.mean(0).tolist())),
                  "era":population["patients"].diagnosis_era.value_counts().to_dict(),
                  "observed_second_lines":int(seen_switch.sum()),"observed_third_lines":int(seen_third.sum()),
                  "observed_deaths":int((death<=observed).sum()),
                  "first_line_median_observed_days":float(np.median(first_end)),
                  "feature_missing_fraction":result[list(NUM)+list(CAT)].isna().mean().to_dict(),
                  "line1_regimen_subtype":pd.crosstab(np.array(CAT["subtype"])[sub],reg).to_dict()}
    else:
        clinical={}
    return {"patients":n,"eligible":len(result),"outcomes":result.outcome.value_counts().to_dict(),
            "seed":seed,**clinical}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patients",type=int,default=50000)
    args=parser.parse_args()
    for sub in ("raw","processed","metadata","literature"):
        (DATA/sub).mkdir(parents=True,exist_ok=True)
    registry=json.loads(SOURCE.read_text(encoding="utf-8"))
    (DATA/"metadata"/"literature_parameters.json").write_text(json.dumps(registry,indent=2),encoding="utf-8")
    (DATA/"metadata"/"simulation_assumptions.json").write_text(json.dumps({"fictional":True,
        "base_seed":42,"stress_seed":9841,"stress_changes":["subtype prevalence","era mix","transition propensity",
        "loss to follow-up","higher biomarker missingness"],
        "assumptions":"All simulator distributions other than published cohort proportions and qualitative source context are modelling assumptions. Weibull progression and mortality, shared frailty, time-varying covariates and simulated treatment decisions are independent of source patient records."},indent=2))
    (DATA/"metadata"/"data_dictionary.json").write_text(json.dumps({"fictional":True,"files":{
        "patients":"Demographics, comorbidities and diagnosis dates","cancer_characteristics":"Subtype and receptor characteristics",
        "metastatic_sites":"Binary fictional baseline site flags","treatment_regimens":"Regimen and broad drug class",
        "treatment_lines":"Line starts/ends and simulated observed transitions","oncology_assessments":"Observed dated first-line states",
        "laboratory_results":"Dated units in indicator names","adverse_events":"Temporary interruption records",
        "outcomes":"Observed line initiation, mortality, confirmed observation and censoring",
        "prediction_landmarks":"One preselected scheduled eligible assessment per patient, with right-censored label"},
        "numeric":NUM,"categorical":CAT,"event":{"0":"censored or observed event-free","1":"second line","2":"death before second line"},
        "time":"days after landmark"},indent=2))
    primary=generate(args.patients,42)
    stress=generate(8000,9841,True,False)
    files={str(p.relative_to(DATA)):sha256(p.read_bytes()).hexdigest() for p in DATA.rglob("*") if p.is_file()
           and p.name!="generation_manifest.json"}
    manifest={"name":"Synth-MBC-50K","fictional":True,"primary":primary,"stress":stress,"sha256":files}
    (DATA/"metadata"/"generation_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    print(json.dumps({"primary":primary,"stress":stress},indent=2))


if __name__=="__main__":
    main()
