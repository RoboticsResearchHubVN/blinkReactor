"""Live retargeting: a human clip edited in Blender (SMPL-X / AMASS or SOMA / BONES-SEED rig) is converted to the robot
skeleton and tracked by a trained retargeting policy in simulation; the robot's motion goes back to Blender.

    python -m blinkreactor.live --ckpt logs/<run>/ckpt_XXXXXX.pt              # server for the Blender add-on
    python -m blinkreactor.live --ckpt ... --offline clip.bvh --out traj.npz   # one clip, no Blender

See ``server.py`` (rollouts), ``wire.py`` (protocol) and ``blender_addon/`` (the Blender side).
"""
