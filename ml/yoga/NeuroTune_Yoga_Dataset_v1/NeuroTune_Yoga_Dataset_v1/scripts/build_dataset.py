"""Regenerate the synthetic NeuroTune Yoga v1 test dataset.

Run from any directory: python scripts/build_dataset.py
All records generated here are fictional test fixtures, never real student data.
"""
from __future__ import annotations
import csv, json, random
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
CATALOG = json.loads((DATA / 'yoga_catalog_source.json').read_text(encoding='utf-8'))
SEED = 20261213
N = 500
LIKERT = ['Not at all', 'Several days', 'More than half the days', 'Nearly every day']
MOODS = ['Happy', 'Calm', 'Neutral', 'Sad', 'Anxious', 'Frustrated', 'Overwhelmed', 'Exhausted', 'Other', 'Prefer not to answer']
STRESS = ['Academic workload', 'Career uncertainty', 'Financial difficulties', 'Family expectations', 'Personal relationships', 'Social isolation', 'Health concerns', 'Other', 'None', 'Prefer not to answer']
FUNCTIONING = ['Not at all', 'Slightly', 'Moderately', 'Considerably', 'Extremely', 'Prefer not to answer']
SUPPORT = ['Not supported at all', 'Slightly supported', 'Moderately supported', 'Well supported', 'Very well supported', 'Prefer not to answer']
DURATION = {'5':5,'10':10,'15':15,'20':20,'30+ minutes':30}

def extract_features(assessment_data, emotional_profile):
    r=assessment_data.get('responses',{})
    prefs=emotional_profile.get('preferences',{})
    context=emotional_profile.get('context',{})
    raw=prefs.get('preferred_duration_minutes')
    duration=DURATION.get(str(raw),10)
    activities=prefs.get('relaxation_activities') or []
    yoga='Yoga' in activities
    no_pref='No preference' in activities
    focus=set()
    if r.get('ANX_04') in {'More than half the days','Nearly every day'}: focus.update({'relaxation','rest'})
    if r.get('ANX_05') in {'More than half the days','Nearly every day'} or r.get('DEP_08') in {'More than half the days','Nearly every day'}: focus.update({'mindful_movement','gentle_movement'})
    if r.get('DEP_03') in {'More than half the days','Nearly every day'}: focus.update({'wind_down','rest'})
    if r.get('DEP_04') in {'More than half the days','Nearly every day'}: focus.update({'gentle_movement','study_break'})
    if r.get('DEP_07') in {'More than half the days','Nearly every day'}: focus.update({'focus','mindfulness'})
    if not focus: focus.update({'relaxation','gentle_movement'})
    mood=context.get('current_mood')
    if mood in {'Anxious','Overwhelmed','Frustrated'}: focus.update({'relaxation','wind_down'})
    if mood=='Exhausted': focus.update({'rest','gentle_movement'})
    return {'focus_tags':sorted(focus),'preferred_duration_minutes':duration,'yoga_selected':yoga,'no_preference':no_pref,'mood':mood,'stress_sources':context.get('stress_sources',[]),'academic_functioning':context.get('academic_functioning')}

def rank_catalog(features, top_k=6):
    ranked=[]
    wanted=set(features['focus_tags'])
    for item in CATALOG['activities']:
        tags=set(item.get('focus_tags',[]))
        overlap=len(tags & wanted)/max(1,len(wanted))
        duration_score=max(0.0,1.0-abs(int(item['duration_minutes'])-features['preferred_duration_minutes'])/30.0)
        bonus=0.08 if item['kind']=='session' else 0.0
        score=round(0.72*overlap+0.20*duration_score+bonus,4)
        matched=sorted(tags & wanted)
        reason='Matched your stated activity preference'
        if matched: reason+=' and assessment themes: '+', '.join(matched)
        reason+=f"; duration is close to your {features['preferred_duration_minutes']}-minute preference."
        ranked.append((score,item,reason))
    ranked.sort(key=lambda x:(-x[0],abs(int(x[1]['duration_minutes'])-features['preferred_duration_minutes']),x[1]['activity_id']))
    chosen=[]
    for kind in ('session','pose','breathing'):
        match=next((x for x in ranked if x[1]['kind']==kind),None)
        if match and match not in chosen: chosen.append(match)
    for entry in ranked:
        if entry not in chosen and len(chosen)<top_k: chosen.append(entry)
    return [{'activity_id':item['activity_id'],'kind':item['kind'],'duration_minutes':item['duration_minutes'],'relevance_score':score,'reason':reason} for score,item,reason in chosen[:top_k]]

def write_csv(path, rows):
    if rows:
        with path.open('w',newline='',encoding='utf-8-sig') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)

def main():
    rng=random.Random(SEED); profiles=[]; candidates=[]
    for i in range(1,N+1):
        responses={}
        for prefix,count in [('ANX',7),('DEP',9)]:
            for j in range(1,count+1): responses[f'{prefix}_{j:02d}']=rng.choices(LIKERT,weights=[38,32,20,10],k=1)[0]
        # Keep the safety-sensitive PHQ-9 item non-positive in these ranking-only fixtures.
        responses['DEP_09']='Not at all'
        responses['CTX_01']=rng.choice(MOODS)
        responses['CTX_02']=[rng.choice(['None','Prefer not to answer'])] if rng.random()<0.12 else rng.sample(STRESS[:8],k=rng.randint(1,3))
        responses['CTX_03']=rng.choice(FUNCTIONING); responses['CTX_04']=rng.choice(SUPPORT)
        activities=[rng.choices(['Yoga','No preference'],weights=[85,15],k=1)[0]]
        responses['PREF_01']=activities
        responses['PREF_02']=[rng.choice(['Indian classical','Western classical','Instrumental','Lo-fi','Nature sounds','Ambient','Devotional','Pop','No preference'])]
        responses['PREF_03']=rng.choice(list(DURATION))
        emotional={'preferences':{'preferred_duration_minutes':DURATION[responses['PREF_03']],'relaxation_activities':activities},'context':{'current_mood':responses['CTX_01'],'stress_sources':responses['CTX_02'],'academic_functioning':responses['CTX_03']}}
        assessment={'questionnaire_version':'v1','responses':responses}
        features=extract_features(assessment,emotional)
        recs=rank_catalog(features) if (features['yoga_selected'] or features['no_preference']) else []
        pid=f'SYN_YOGA_{i:04d}'
        profiles.append({'profile_id':pid,'synthetic_data':True,'data_notice':'Synthetic test profile; not a real person, clinical record, or student feedback.','questionnaire_version':'v1','assessment_data':assessment,'emotional_profile':emotional,'extracted_features':features,'recommendation_status':'ok' if recs else 'preference_not_selected','recommendations':recs,'safety_note':'Safety is not simulated or evaluated in this dataset.'})
        for rank,item in enumerate(recs,1):
            cat=next(x for x in CATALOG['activities'] if x['activity_id']==item['activity_id'])
            candidates.append({'profile_id':pid,'synthetic_data':True,'rank':rank,'activity_id':item['activity_id'],'kind':item['kind'],'duration_minutes':item['duration_minutes'],'relevance_score_rule_based':item['relevance_score'],'focus_tags':'|'.join(features['focus_tags']),'activity_focus_tags':'|'.join(cat.get('focus_tags',[])),'preferred_duration_minutes':features['preferred_duration_minutes'],'feedback_label':'','effectiveness_label':'','label_status':'NO_GROUND_TRUTH_LABELS'})
    DATA.mkdir(exist_ok=True)
    write_csv(DATA/'synthetic_assessment_profiles_500.csv',[{'profile_id':p['profile_id'],'synthetic_data':True,'questionnaire_version':'v1','responses_json':json.dumps(p['assessment_data']['responses'],ensure_ascii=False),'emotional_profile_json':json.dumps(p['emotional_profile'],ensure_ascii=False),'focus_tags':'|'.join(p['extracted_features']['focus_tags']),'preferred_duration_minutes':p['extracted_features']['preferred_duration_minutes'],'yoga_selected':p['extracted_features']['yoga_selected'],'no_preference':p['extracted_features']['no_preference'],'recommendation_status':p['recommendation_status'],'data_notice':'SYNTHETIC ONLY'} for p in profiles])
    write_csv(DATA/'synthetic_recommendation_candidates.csv',candidates)
    (DATA/'neurotune_yoga_dataset_v1.json').write_text(json.dumps({'dataset_name':'NeuroTune Yoga Dataset v1','synthetic_data_notice':'All profiles are fictional synthetic test fixtures; not real student data or feedback.','catalogue':CATALOG,'profiles':profiles},ensure_ascii=False,indent=2),encoding='utf-8')
    print(f'Generated {len(profiles)} profiles and {len(candidates)} candidate rows using seed {SEED}.')
if __name__=='__main__': main()
