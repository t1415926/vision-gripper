"""Explicitly bounded runtime-only changes when continuing a saved policy."""
RUNTIME_FIELDS = frozenset({'workers','rollout_decisions','inference_gpus','sim_gpus',
    'collector_gpus','device','egl_gpu','expert_replicas_per_gpu','max_hours','checkpoint_every','tensorboard','run_kind'})
def validate_resume_config(old,new):
    changed={key for key in old.keys()|new.keys() if old.get(key)!=new.get(key)}
    allowed=set(RUNTIME_FIELDS)
    # Explicit curriculum fork only; model/reward/optimizer semantics remain strict.
    if new.get('resume_curriculum_change')=='stage-mixture-v1':
        from .curriculum_mix import weights
        if weights(new) is None:raise ValueError('Curriculum continuation requires stage weights')
        allowed.update({'curriculum_stage_weights','resume_curriculum_change'})
    if new.get('resume_action_semantics_change')=='binary-gripper-kl-v1':
        from .action_distribution import VERSION
        if new.get('action_distribution_version')!=VERSION or not new.get('single_grasp',{}).get('lock_after_close'):
            raise ValueError('Action semantics fork requires binary gripper and closure lock')
        if new.get('kl_estimator')!='analytic-executed-prefix-v1':raise ValueError('Action semantics fork requires matching analytic KL')
        allowed.update({'action_distribution_version','resume_action_semantics_change','kl_estimator','kl_check_batch','kl_check_interval'})
    forbidden=changed-allowed
    if forbidden:raise ValueError('Resume changes training semantics: '+', '.join(sorted(forbidden)))
    if old['workers']*old['rollout_decisions']!=new['workers']*new['rollout_decisions']:
        raise ValueError('Resume must preserve rollout batch size')
