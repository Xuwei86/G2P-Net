G2P-Net: Gated Glance-to-Parallel Analysis Network

G2P-Net is a biologically-inspired, lightweight vision backbone. It simulates the human "glance-and-focus" mechanism to achieve high performance on edge devices within a 0.3G–1.0G FLOPs constraint.

Key Innovations

GSA (Glance-Scene Attention): Extracts global saliency cues with zero additional parameters.

G-LSAE: A gated encoder that dynamically fuses global priors with local high-frequency details.

Spatial-for-Capacity: A design strategy that uses aggressive early downsampling to allow for a wider and deeper network structure.

Repository Structure

g2p.py: Main model definition.

modules.py: Implementation of core components (GSA, G-LSAE, IRB).

g2p_config.py & .yaml: Configuration for different model scales.

weight/: Pre-trained checkpoints.

visual.png: Visualization of the bio-inspired workflow.
