"""Scene-id-free successful-trajectory templates."""
from collections import defaultdict
import logging
from .scene_topo_memory import _keywords,_now,normalize_object_name,normalize_room_name
TRANS={'corridor','hallway','hall','entryway','unknown room'}
def role(x):
 x=normalize_room_name(x); return 'transition' if x in TRANS else x
def node(i): return {'role':role(i.get('room_name')),'objects':sorted(set(normalize_object_name(x) for x in i.get('visible_objects',[]) if x))[:12],'keywords':sorted(_keywords(i.get('visual_summary','')))[:16]}
def sim(a,b):
 ro=float(a['role']==b['role'] and a['role']!='unknown room'); A=set(a['objects']);B=set(b['objects']); C=set(a['keywords']);D=set(b['keywords'])
 return .65*ro+.25*(len(A&B)/float(len(A|B)) if A|B else 0)+.1*(len(C&D)/float(len(C|D)) if C|D else 0)
def nxt(ns,p):
 for x in ns[p+1:]:
  if x['role'] not in (ns[p]['role'],'unknown room'): return x['role']
 return ''
def match(cur,t,w):
 ns=t['nodes']; best=None
 for p in range(len(ns)-1):
  n=min(w,len(cur),p+1); r=nxt(ns,p)
  if n and r:
   s=sum(sim(cur[-n+j],ns[p-n+1+j]) for j in range(n))/n
   if best is None or s>best['score']: best={'score':s,'next_role':r,'template_id':t['template_id'],'target_role':t.get('target_role')}
 return best
def install(C):
 if getattr(C,'_cst',False): return
 C._cst=True; up,ok,get=C.update_from_observation,C.update_after_success,C.retrieve_target_memory
 def U(self,o,d,i):
  z=up(self,o,d,i); info=self._observation_from_inputs(o,d,i)
  if getattr(self,'_cst_ep',None)!=info.get('episode_id'): self._cst_ep=info.get('episode_id');self._cst_trace=[]
  x=node(info)
  if not self._cst_trace or self._cst_trace[-1]!=x:self._cst_trace.append(x)
  return z
 def O(self,target,final,traj):
  rid=ok(self,target,final,traj)
  if getattr(self,'cross_scene_templates_enabled',False) and len(getattr(self,'_cst_trace',[]))>1:
   t=normalize_object_name(target); ns=list(self._cst_trace); fr=role((self.memory['rooms'].get(rid)or{}).get('room_name'))
   if fr!='unknown room' and ns[-1]['role']!=fr: ns.append({'role':fr,'objects':[t],'keywords':[t]})
   xs=self.memory.setdefault('cross_scene_templates',[]); xs.append({'template_id':t+':'+str(traj.get('episode_id')),'target_object':t,'nodes':ns,'target_role':fr,'success':True,'created_at':_now()})
  return rid
 def G(self,target,current_room=None):
  template_mode=bool(getattr(self,'cross_scene_templates_enabled',False)); r={} if template_mode else dict(get(self,target,current_room=current_room)or{}); cur=getattr(self,'_cst_trace',[])
  if not template_mode or len(cur)<2:return r
  ms=[match(cur,t,int(getattr(self,'cross_scene_template_window',3))) for t in self.memory.get('cross_scene_templates',[]) if t.get('target_object')==normalize_object_name(target)] ;ms=[x for x in ms if x]
  if not ms:return r
  top=sorted(ms,key=lambda x:x['score'],reverse=True)[:5]; votes=defaultdict(float)
  for x in top:votes[x['next_role']]+=x['score']
  nr,v=max(votes.items(),key=lambda x:x[1]); q=top[0]['score']*v/sum(votes.values())
  if q<float(getattr(self,'cross_scene_template_min_alignment',.76)):return r
  t=dict(top[0],next_role=nr,alignment_confidence=round(q,4));r.update(found_memory=True,relation='cross_scene_template',target_room_name=t.get('target_role')or nr,cross_scene_template=t,cross_scene_bias_required=True,confidence=max(float(r.get('confidence')or 0),q))
  return r
 C.update_from_observation,C.update_after_success,C.retrieve_target_memory=U,O,G
