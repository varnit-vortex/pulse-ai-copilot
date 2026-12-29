# ==============================================================================
# File: graph.py
# What this file does in plain English:
# This file is the "Air Traffic Controller" of PulseAI!
# Using LangGraph (a framework for building multi-step AI workflows), it connects
# 7 specialized workers like stations on a factory assembly line:
#   1. Input Guardrail  -> Hides private Indian IDs and blocks prompt hackers.
#   2. Intent Router    -> Spots emergencies, then picks Policy Answer, Patient Vitals or Greeting.
#   3. Clinical RAG     -> Searches the 12 hospital SOP rulebooks in ChromaDB.
#   4. Patient Triage   -> Checks live patient vitals and calculates ICU risk.
#   5. Output Guardrail -> Measures word overlap with the rulebook text and saves chat history.
#   6. Small Talk       -> Answers greetings, thanks and goodbyes without any search.
#   7. Emergency        -> Tells users with warning signs to get emergency care now.
# Every worker reads and updates a shared clipboard called "AgentState".
# ==============================================================================

import os, json, re
from typing import Dict, Any, List, Optional, TypedDict
from langgraph.graph import StateGraph, END
from guardrails import mask_pii, detect_prompt_injection, measure_word_overlap
from tools import check_patient_triage_status
from knowledge_base import KB_DOCUMENTS, FALLBACK_THRESHOLD
from rag_core import get_rag_core


CONVERSATION_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'conversations')
# Session IDs become file names, so only these characters are allowed (no dots or slashes)
SESSION_ID_PATTERN = r'^[A-Za-z0-9_-]{1,64}$'


# Function: conversation_path
# What it does: Returns the chat file for a session, refusing any ID that could
# point outside the chat folder.
def conversation_path(session_id: str) -> str:
    """Return the chat history path, or raise ValueError for an unsafe session ID."""
    if not isinstance(session_id, str) or not re.fullmatch(SESSION_ID_PATTERN, session_id) or session_id.endswith('\n'):
        raise ValueError('session_id must be 1-64 letters, digits, hyphens or underscores')
    return os.path.join(CONVERSATION_DIR, f'{session_id}.json')


# Class: AgentState
# What it represents:
# Think of this as a shared hospital clipboard that travels from node to node.
# Each worker reads what it needs (like the patient's question) and writes its
# own findings onto the clipboard (like detected intent, retrieved SOPs, or risk).
class AgentState(TypedDict):
    """Shared state dictionary passed between every node in the PulseAI graph."""
    session_id: str
    sanitized_query: str
    pii_redacted: Dict[str, int]
    intent: str
    emergency: Optional[str]
    patient_id: Optional[str]
    retrieved_docs: List[Dict[str, Any]]
    tool_output: Optional[Dict[str, Any]]
    final_response: str
    reasoning_steps: List[str]
    word_overlap_ratio: Optional[float]
    is_blocked: bool
    block_reason: Optional[str]
    turn_count: int


# Function: input_guardrail_node (Node 1)
# What it does: The very first checkpoint! The message is already masked by
# new_state before it enters the graph; this masks again as a safety net and flags
# prompt-injection attacks.
def input_guardrail_node(state: AgentState) -> AgentState:
    """Redact Indian PII and detect prompt-injection attacks on inbound queries."""
    sanitized, extra = mask_pii(state.get('sanitized_query', ''))
    masked_before = state.get('pii_redacted', {})
    counts = {k: masked_before.get(k, 0) + n for k, n in extra.items()}
    is_injection = detect_prompt_injection(sanitized)
    reasoning = state.get('reasoning_steps', [])
    reasoning.append(f'Node 1 (Input Guardrail): PII Masked={sum(counts.values())} entities. Injection Detected={is_injection}')
    state['sanitized_query'] = sanitized
    state['pii_redacted'] = counts
    state['is_blocked'] = is_injection
    if is_injection:
        state['block_reason'] = 'PROMPT_INJECTION_DETECTED'
        state['intent'] = 'GUARDRAIL_BLOCKED'
    return state


# Small-talk phrases, grouped by the kind of reply they get. A message only counts
# as small talk when these phrases (plus filler words) cover ALL of it.
# Keep in sync with the offline JavaScript copy in index.html.
SMALL_TALK_PHRASES = {
    'intro': r'(?:can you |could you )?(?:please )?help(?: me)?|who are you|what are your capabilities|what can you do(?: for me)?',
    'goodbye': r'bye(?: bye)?|good ?bye|good night|see (?:you|ya)(?: later| soon| tomorrow)?|take care|have a (?:good|great|nice) (?:day|evening|night)',
    'thanks': r'(?:thanks|thank ?you|thx)(?: so much| very much| a lot)?(?: for (?:your|the|all your) help| for helping(?: me)?)?|much appreciated',
    'hello': r'hi+|hello|hey+|hiya|greetings|namaste|good (?:morning|afternoon|evening|day)|how are you(?: doing)?(?: today)?',
}
SMALL_TALK_FILLER = r'ok|okay|no|great|perfect|cool|got it|there|pulse ?ai|team|doctor|sir|madam|again|for now|and|please'
SMALL_TALK_REPLIES = {
    'intro': 'Hello! I am PulseAI, your Autonomous Healthcare Operations & Clinical RAG Copilot. I can help you retrieve official hospital clinical guidelines, check patient emergency triage status & vitals, explain cashless health insurance policies, and guide you on admission KYC requirements. How may I assist you today?',
    'goodbye': 'Goodbye, and take care! I am here whenever you need me.',
    'thanks': "You're welcome! Let me know if there is anything else I can help with.",
    'hello': 'Hello! How can I help you today?',
}


# Function: classify_small_talk
# What it does: Returns which kind of small talk a message is, or None if it
# contains anything else. Unknown words always mean None, so a greeting with a
# medical question attached is never mistaken for a plain greeting.
def classify_small_talk(text: str) -> Optional[str]:
    """Return 'intro', 'goodbye', 'thanks' or 'hello' for pure small talk, else None."""
    cleaned = re.sub("['\u2019]", '', text.lower())
    cleaned = re.sub('[\\s.,!?;:()\\-\u2013\u2014\u2026👋🙏😊🙂👍]+', ' ', cleaned).strip()
    any_phrase = rf"\b(?:{'|'.join([*SMALL_TALK_PHRASES.values(), SMALL_TALK_FILLER])})\b"
    if re.sub(any_phrase, '', cleaned).strip():
        return None
    # Compare whole matched phrases, so "help" inside "thanks for your help" is not 'intro'
    matched = re.findall(any_phrase, cleaned)
    for kind, phrases in SMALL_TALK_PHRASES.items():
        if any(re.fullmatch(phrases, m) for m in matched):
            return kind
    return None


# Warning signs that must always get the emergency reply. This is a word list, not a
# diagnosis: when in doubt it matches, because a false alarm is safer than a miss.
# Keep in sync with the offline JavaScript copy in index.html.
EMERGENCY_PATTERNS = {
    'self_harm': [
        r'suicid(?:e|al)|khudkushi|self ?harm(?:ing)?|better off dead|no reason to live',
        r'kill(?:ing)? (?:myself|himself|herself|themselves)|(?:harm|harming|hurting|cutting) (?:myself|himself|herself|themselves)',
        r'(?:want|wants|wanted|going|thinking)(?: [a-z]+){0,3} (?:hurt|cut) (?:myself|himself|herself|themselves)',
        r'(?:end|ending|take|taking) (?:my|his|her|their) (?:own )?life|(?:want|wants|wanted) to die',
        r'(?:dont|do not|doesnt|does not) want to (?:live|be alive)|marna chah(?:ta|ti)',
    ],
    'medical': [
        # Chest and heart
        r'chest(?: [a-z]+){0,2} (?:pains?|hurts?|hurting|aches?|tight|tightness|pressure|heavy|heaviness|discomfort|burning)',
        r'(?:pains?|aches?|tightness|pressure|heaviness|discomfort|burning)(?: [a-z]+){0,3} chest',
        r'heart attack|cardiac arrest|heart(?: has)? stopped|no pulse',
        # Breathing
        r'(?:cant|cannot|can not|couldnt|unable|not|isnt|struggling|struggles|hard|difficult|difficulty|trouble|problems?|barely|hardly|stopped)(?: [a-z]+){0,2} breath(?:e|ing)?',
        r'breath(?:ing)?(?: [a-z]+)? (?:difficulty|difficulties|problems?|trouble|issues?)|short(?:ness)? of breath|breathless(?:ness)?',
        r'gasping|chok(?:ing|ed)|suffocat(?:ing|ed)|turning blue',
        # Consciousness, seizure, stroke signs
        r'unconscious|unresponsive|(?:lost|losing) consciousness|passed out|passing out|faint(?:ed|ing)|collapsed?|(?:not|wont|cant|isnt) (?:wake|waking)(?: [a-z]+)? ?up',
        r'(?:he|she|they|mother|father|mom|dad|baby|child|son|daughter|wife|husband|patient)(?: is| are)? not responding',
        r'seizures?|convuls(?:ion|ions|ing)|having (?:a fit|fits)',
        r'(?:heat ?)?stroke|face(?: [a-z]+){0,2} (?:drooping|droopy|numb)|slurr(?:ed|ing)|sudden(?:ly)? (?:numb|numbness|weak|weakness|confusion|confused)|paralys(?:ed|is)',
        # Bleeding, allergy, poisoning, injury, severe pain
        r'bleeding|blood loss|(?:vomiting|coughing|throwing|spitting)(?: up)? blood',
        r'anaphyla(?:xis|ctic)|allergic reaction|(?:throat|tongue|face|lips)(?: [a-z]+){0,2} (?:swelling|swollen|closing)|swollen (?:throat|tongue|face|lips)',
        r'overdos(?:e|ed|ing)|poison(?:ed|ing)?|(?:too many|too much)(?: [a-z]+)? (?:pills|tablets|medicines?|medication)|swallowed|snake ?bite',
        r'electrocuted|electric shock|drown(?:ed|ing)|head injury|severe burns?|(?:severe|unbearable|excruciating)(?: [a-z]+){0,2} pain',
        # Vague but worsening
        r'worse|worsen(?:ing|ed|s)?|deteriorat(?:ing|ed|es)|not (?:getting|feeling)(?: any)? better|pain(?: [a-z]+){0,2} (?:increasing|unbearable|spreading)',
        # Asking for urgent help
        r'(?:this is|its|it is) an emergency|^emergency$|(?:need|call|send)(?: [a-z]+){0,2} ambulance|(?:am|is) dying',
        # Hinglish
        r'(?:seene|sine|chhati|chati|chaati)(?: [a-z]+){0,2} (?:dard|jalan)|dil ka daura|behosh|dard(?: [a-z]+){0,2} (?:badh|tez)',
        r'sa+ns(?: [a-z]+){0,3} (?:nahi|nahin|nhi|takleef|taklif|dikkat|ruk|phool)|(?:takleef|taklif|dikkat)(?: [a-z]+){0,3} sa+ns|khoon(?: [a-z]+){0,2} (?:beh|nikal)',
    ],
}
# Words showing that the user also wants an answer from the rulebooks
RULEBOOK_WORDS = r'protocols?|polic(?:y|ies)|criteria|guidelines?|procedures?|process|sops?|rules?|timings?|visiting hours|insurance|icu|triag(?:e|ed|ing)'
EMERGENCY_REPLIES = {
    'medical': '🚨 **This may be an emergency. Please get medical help now.**\n\n• Call **112** immediately.\n• **108** is an ambulance number available in most states.\n• Or go to the nearest emergency department.\n\nDo not wait for a reply here. If you are already in the hospital, alert the nearest nurse or doctor. I cannot assess symptoms or give a diagnosis.',
    'self_harm': '💙 **I am sorry, this sounds very hard. Nobody has to face this alone.**\n\n• If anyone is in immediate danger, call **112** now.\n• To talk to someone, call Tele-MANAS, the mental health helpline, on **14416**.\n\nIf you can, stay with someone you trust. If you are already in the hospital, tell the nearest nurse or doctor. I cannot assess symptoms or give a diagnosis.',
}
EMERGENCY_LINE = 'If this is an emergency, call **112** now.'


# Function: detect_emergency
# What it does: Looks for warning signs and returns which emergency reply is needed.
# It never names a condition; it only decides whether to tell the user to get help.
def detect_emergency(text: str) -> Optional[str]:
    """Return 'self_harm' or 'medical' if the text has a warning sign, else None."""
    cleaned = re.sub('[^a-z0-9]+', ' ', re.sub("['\u2019]", '', text.lower())).strip()
    for kind, patterns in EMERGENCY_PATTERNS.items():
        if re.search(rf"\b(?:{'|'.join(patterns)})\b", cleaned):
            return kind
    return None


# Function: intent_router_node (Node 2)
# What it does: Reads the cleaned question and acts like a hospital receptionist:
# warning signs go to Emergency first, unless the user also gave a Patient ID or
# asked about hospital rules (then the warning is added above the normal answer);
# if the user mentions a Patient ID (like PLS-PAT-1004) or words like "vitals"
# or "ward", it routes to Patient Triage; if the whole message is small talk, it
# routes to Small Talk; otherwise, it routes to Policy RAG.
def intent_router_node(state: AgentState) -> AgentState:
    """Classify the cleaned query into EMERGENCY, PATIENT_TRIAGE, GREETING or CLINICAL_RAG."""
    if state.get('is_blocked', False):
        return state
    query = state.get('sanitized_query', '')
    reasoning = state.get('reasoning_steps', [])
    pat_match = re.search('PLS-PAT-\\d{4}|PAT-\\d{4}', query, re.IGNORECASE)
    emergency = detect_emergency(query)
    state['emergency'] = emergency
    wants_rulebook = bool(re.search(rf'\b(?:{RULEBOOK_WORDS})\b', query.lower()))
    if emergency and not pat_match and not wants_rulebook:
        state['intent'] = 'EMERGENCY'
        reasoning.append('Node 2 (Intent Router): Classified as EMERGENCY')
    # With a warning sign, only an explicit Patient ID may open a patient record
    elif pat_match or (not emergency and any((w in query.lower() for w in ['patient status', 'triage status', 'admission status', 'vitals', 'ward']))):
        if pat_match:
            pid = pat_match.group(0).upper()
            if not pid.startswith('PLS-'):
                pid = 'PLS-' + pid
            state['patient_id'] = pid
        else:
            state['patient_id'] = 'PLS-PAT-1004'
        state['intent'] = 'PATIENT_TRIAGE'
        reasoning.append(f"Node 2 (Intent Router): Classified as PATIENT_TRIAGE for {state['patient_id']}")
    elif classify_small_talk(query):
        state['intent'] = 'GREETING'
        reasoning.append('Node 2 (Intent Router): Classified as GREETING')
    else:
        state['intent'] = 'CLINICAL_RAG'
        reasoning.append('Node 2 (Intent Router): Classified as CLINICAL_RAG')
    return state


# Function: rag_agent_node (Node 3)
# What it does: Answers hospital policy and medical guideline questions!
# Searches ChromaDB for official SOPs and politely refuses out-of-scope
# questions (like cooking recipes) if the match score falls below our 0.31 safety threshold.
def rag_agent_node(state: AgentState) -> AgentState:
    """Retrieve grounded clinical guidelines from ChromaDB or return safe fallback."""
    query = state.get('sanitized_query', '')
    reasoning = state.get('reasoning_steps', [])
    rag = get_rag_core()
    results = rag.retrieve(query, strategy='sentence', top_k=2)
    if not results or results[0]['similarity'] < FALLBACK_THRESHOLD:
        sim = results[0]['similarity'] if results else 0.0
        state['final_response'] = "I am very sorry, but I do not have information regarding this inquiry as it is outside PulseAI's clinical guidelines and hospital operations. If you would like to know about our healthcare services, emergency ICU triage criteria, patient admission tracking, or cashless insurance guidelines, please feel free to ask—I would be more than happy to assist you!\n\n" + EMERGENCY_LINE
        state['retrieved_docs'] = []
        reasoning.append(f'Node 3 (Clinical RAG): Top similarity {sim:.2f} < Fallback {FALLBACK_THRESHOLD}. Triggered humble out-of-scope fallback.')
    else:
        top_doc = results[0]
        full_doc = next((doc for doc in KB_DOCUMENTS if doc['doc_id'] == top_doc['doc_id']), None)
        full_content = full_doc['content'] if full_doc else top_doc['content']
        state['retrieved_docs'] = [{**top_doc, 'content': full_content}]
        state['final_response'] = f"According to PulseAI Clinical Protocol ({top_doc['doc_id']} - {top_doc['title']}):\n\n{full_content}\n\nPlease let me know if you require further assistance regarding clinical admission or medical guidelines."
        reasoning.append(f"Node 3 (Clinical RAG): Retrieved {top_doc['doc_id']} (full protocol) with similarity {top_doc['similarity']:.2f}")
    return state


# Function: small_talk_node (Node 6)
# What it does: Gives a short friendly reply to greetings, thanks and goodbyes
# without searching the rulebooks.
def small_talk_node(state: AgentState) -> AgentState:
    """Reply to pure small talk without running retrieval."""
    kind = classify_small_talk(state.get('sanitized_query', '')) or 'hello'
    state['final_response'] = SMALL_TALK_REPLIES[kind]
    state['retrieved_docs'] = []
    state.get('reasoning_steps', []).append(f'Node 6 (Small Talk): Replied to {kind} without retrieval.')
    return state


# Function: emergency_node (Node 7)
# What it does: Tells the user to get emergency care now. The text is fixed, so it
# never diagnoses, and no search runs.
def emergency_node(state: AgentState) -> AgentState:
    """Return the fixed emergency reply without running retrieval."""
    kind = state.get('emergency') or 'medical'
    state['final_response'] = EMERGENCY_REPLIES[kind]
    state['retrieved_docs'] = []
    state.get('reasoning_steps', []).append('Node 7 (Emergency): Fixed emergency guidance given without retrieval.')
    return state


# Function: patient_triage_node (Node 4)
# What it does: Looks up a specific patient's vitals (SpO2, Heart Rate, BP) and
# computes their Clinical Risk Score; formats a clear doctor/attendant summary
# highlighting whether Level 1 ICU escalation (>= 0.65) has been triggered.
def patient_triage_node(state: AgentState) -> AgentState:
    """Fetch patient telemetry and compute ICU escalation status."""
    pid = state.get('patient_id', 'PLS-PAT-1004')
    reasoning = state.get('reasoning_steps', [])
    tool_res = check_patient_triage_status(pid)
    state['tool_output'] = tool_res
    if tool_res.get('status') == 'error':
        state['final_response'] = f"⚠️ Patient Record Not Found: {tool_res.get('error_message')}"
        reasoning.append(f'Node 4 (Patient Triage): Error looking up {pid}')
    else:
        crit_str = '🚨 YES (CRITICAL REVIEW)' if tool_res['flagged_for_critical_icu_review'] else 'NO (Normal SLA)'
        escalate_str = '🔴 HIGH PRIORITY ICU ESCALATION TRIGGERED' if tool_res['requires_icu_escalation'] else '🟢 NORMAL CLINICAL OBSERVATION'
        state['final_response'] = f"🏥 **PulseAI Patient Triage & Clinical Summary**\n\n• **Patient Record**: `{tool_res['record_id']}` ({tool_res['patient_name']})\n• **Department & Diagnosis**: {tool_res['department']} — *{tool_res['diagnosis']}*\n• **Admission Status**: {tool_res['admission_status']} ({tool_res['assigned_ward']})\n• **Current Vitals**: SpO2: **{tool_res['sp_o2_percentage']}%** | HR: **{tool_res['heart_rate_bpm']} bpm** | BP: **{tool_res['systolic_bp_mmhg']} mmHg**\n• **Duration Admitted**: {tool_res['days_admitted']} days\n• **Critical ICU Review Flag**: {crit_str}\n• **Clinical Risk Score**: **`{tool_res['clinical_risk_score']:.4f} / 1.0000`** *(ICU Threshold: 0.65)*\n\n**Status**: {escalate_str}\n**Action**: {tool_res['action_summary']}"
        reasoning.append(f"Node 4 (Patient Triage): Lookup complete. Risk Score={tool_res['clinical_risk_score']:.4f}, Escalation={tool_res['requires_icu_escalation']}")
    return state


# Function: output_guardrail_node (Node 5)
# What it does: The final quality-control gate before replying! Blocks security
# threats with a warning, scores how faithful our reply is to retrieved SOPs,
# and saves the conversation turn cleanly to a session JSON log file.
def output_guardrail_node(state: AgentState) -> AgentState:
    """Measure word overlap, enforce security blocks, and persist chat history."""
    reasoning = state.get('reasoning_steps', [])
    if state.get('is_blocked', False):
        state['final_response'] = '🚫 **Security Warning**: Your request contains restricted system override or prompt injection instructions. PulseAI strictly processes healthcare operations and clinical policy queries.\n\n' + EMERGENCY_LINE
        state['word_overlap_ratio'] = None
        reasoning.append('Node 5 (Output Guardrail): Request blocked with security warning.')
        return state
    resp = state.get('final_response', '')
    retrieved = ' '.join([d.get('content', '') for d in state.get('retrieved_docs', [])])
    score = measure_word_overlap(resp, retrieved)
    state['word_overlap_ratio'] = score
    if score is None:
        reasoning.append('Node 5 (Output Guardrail): No rulebook text used, so word overlap was not measured.')
    else:
        reasoning.append(f'Node 5 (Output Guardrail): Word-overlap ratio {score:.2f}')
    # Warning signs plus a Patient ID or rulebook question: warning first, then the answer
    if state.get('emergency') and state.get('intent') != 'EMERGENCY':
        notice = EMERGENCY_REPLIES[state['emergency']]
        has_answer = state.get('tool_output') or state.get('retrieved_docs')
        state['final_response'] = f'{notice}\n\n---\n\n{resp}' if has_answer else notice
        reasoning.append('Node 5 (Output Guardrail): Emergency guidance placed first.')
    conv_file = conversation_path(state.get('session_id', 'default_session'))
    os.makedirs(CONVERSATION_DIR, exist_ok=True)
    history = []
    if os.path.exists(conv_file):
        try:
            with open(conv_file, 'r') as f:
                history = json.load(f)
        except Exception:
            history = []
    history.append({'turn': len(history) + 1, 'sanitized_query': state.get('sanitized_query'), 'intent': state.get('intent'), 'final_response': state.get('final_response'), 'reasoning_steps': state.get('reasoning_steps'), 'word_overlap_ratio': state.get('word_overlap_ratio')})
    with open(conv_file, 'w') as f:
        json.dump(history, f, indent=2)
    state['turn_count'] = len(history)
    return state


# Function: route_intent
# What it does: Conditional router used by LangGraph edges — inspects state['intent']
# and tells the graph which station to visit next.
def route_intent(state: AgentState) -> str:
    """Return the next LangGraph node name based on classified query intent."""
    intent = state.get('intent', 'CLINICAL_RAG')
    if intent == 'GUARDRAIL_BLOCKED':
        return 'output_guardrail'
    elif intent == 'PATIENT_TRIAGE':
        return 'patient_triage'
    elif intent == 'GREETING':
        return 'small_talk'
    elif intent == 'EMERGENCY':
        return 'emergency'
    else:
        return 'rag_agent'


# Function: build_pulse_graph
# What it does: Wires all 7 stations and conditional arrows together into a
# compiled, runnable LangGraph application.
def build_pulse_graph():
    """Assemble and compile the 7-node PulseAI LangGraph StateGraph."""
    workflow = StateGraph(AgentState)
    workflow.add_node('input_guardrail', input_guardrail_node)
    workflow.add_node('intent_router', intent_router_node)
    workflow.add_node('rag_agent', rag_agent_node)
    workflow.add_node('patient_triage', patient_triage_node)
    workflow.add_node('small_talk', small_talk_node)
    workflow.add_node('emergency', emergency_node)
    workflow.add_node('output_guardrail', output_guardrail_node)
    workflow.set_entry_point('input_guardrail')
    workflow.add_edge('input_guardrail', 'intent_router')
    workflow.add_conditional_edges('intent_router', route_intent, {'rag_agent': 'rag_agent', 'patient_triage': 'patient_triage', 'small_talk': 'small_talk', 'emergency': 'emergency', 'output_guardrail': 'output_guardrail'})
    workflow.add_edge('rag_agent', 'output_guardrail')
    workflow.add_edge('patient_triage', 'output_guardrail')
    workflow.add_edge('small_talk', 'output_guardrail')
    workflow.add_edge('emergency', 'output_guardrail')
    workflow.add_edge('output_guardrail', END)
    return workflow.compile()


# Pre-compile the workflow once on import so API requests execute instantaneously
PULSE_APP = build_pulse_graph()


# Function: new_state
# What it does: Builds the starting clipboard. ID and phone numbers are masked here,
# before the graph runs, so no node, log or checkpoint ever receives the raw text.
def new_state(user_query: str, session_id: str) -> AgentState:
    """Return a fresh AgentState holding only the masked query."""
    conversation_path(session_id)  # reject an unsafe ID before doing any work
    sanitized, counts = mask_pii(user_query)
    return {'session_id': session_id, 'sanitized_query': sanitized, 'pii_redacted': counts, 'intent': '', 'emergency': None, 'patient_id': None, 'retrieved_docs': [], 'tool_output': None, 'final_response': '', 'reasoning_steps': [], 'word_overlap_ratio': None, 'is_blocked': False, 'block_reason': None, 'turn_count': 1}


# Function: run_pulse_agent
# What it does: Clean helper function to send any question + session ID into the
# compiled PulseAI graph and get back the full response and reasoning steps.
def run_pulse_agent(user_query: str, session_id: str='pulse_session_001') -> Dict[str, Any]:
    """Invoke the compiled PulseAI workflow with a fresh initial AgentState."""
    return PULSE_APP.invoke(new_state(user_query, session_id))


if __name__ == '__main__':
    print('Testing PulseAI Graph...')
    res = run_pulse_agent('What is the emergency triage protocol for SpO2 below 90%?')
    print('Response:', res['final_response'])
    print('Reasoning:', res['reasoning_steps'])
