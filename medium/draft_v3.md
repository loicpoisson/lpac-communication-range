# When More Communication Hurts: Debugging a Graph Neural Network for Robot Swarms

*Give a swarm of robots better radios and a learned controller can get worse. We traced why to a single input image, fixed it without retraining, and built a graph model that holds up, and even improves, as the radios get better.*

By Claire Fitussi, Harold Gardon, Loïc Poisson as part of the Stanford CS224W course project.

<!-- FIGURE 0: figures/fig0_hook.gif
Caption: The same 32 robots and the same trained network in the same environment, with a communication range of 1024 m. Left: the controller as released. Right: one input image redrawn at a fixed scale, with no retraining. The number is the coverage cost divided by an all-knowing optimum (lower is better). -->

---

## The paradox

A robot that hears more of its teammates knows more, so a team with better radios should do at least as well as before. A controller can always ignore what it does not need.

We took LPAC [1], a graph neural network controller for robot swarms, and ran its released checkpoint at five communication ranges. It was trained with a 128 m range, and at 256 m it does very well: its coverage cost is 1.70 times that of an all-knowing controller, well ahead of a classical centralized algorithm (2.33). At 1024 m, where every robot hears almost the whole team, the cost climbs to **6.15**.

This post explains why. In short, the graph was never the problem. The neighbourhood enters the model twice, once as the edges of the GNN and once as a small picture of where the neighbours are, and it is the picture that does not transfer to longer ranges. Along the way we found a fix that needs no retraining, a model whose cost keeps improving from 256 to 512 m and holds beyond, and a result on how to wire teams whose robots have different radios.

The [accompanying Colab notebook](https://colab.research.google.com/github/loicpoisson/lpac-communication-range/blob/main/medium/lpac_range_colab.ipynb) reproduces the main experiments on a free CPU runtime, on a smaller set of environments, and every number of the study is in an interactive report: [loicpoisson.github.io/lpac-range-transfer](https://loicpoisson.github.io/lpac-range-transfer/).

## The task: coverage control

Thirty-two robots are dropped into a 1024 m × 1024 m world. Somewhere in it is an *importance density*: think of where wildfire smoke, survivors or crop disease are most likely to be. The robots must spread out so that important points are close to a robot. The *coverage cost* measures how far, on average, important points are from their nearest robot. Lower is better.

If someone knew the whole density, a classical algorithm would solve this: each robot repeatedly moves to the weighted centre of the region it is closest to (Lloyd's algorithm, or *CVT*). We use this *clairvoyant* CVT as the yardstick and report every cost as a ratio to it, averaged over a 600-step episode; 1.0 would be perfect. Our classical baseline is a *centralized* CVT that knows every robot's position but only the part of the density the team has sensed (2.33 on our 40 test environments).

The catch is that no robot knows the density. Each one only senses a 64 m × 64 m footprint around itself. To do well, it must learn about the rest of the world from its teammates.

**The data.** Everything comes from the simulator released with LPAC, CoverageControl [1]. An *environment* is a random importance density (a mixture of Gaussian hot spots) plus random starting positions for the 32 robots. For evaluation we use the 11 environments released by the authors, and 40 new ones we generated with the same generator so that no conclusion rests on 11 maps.

Training data is produced by imitation. The clairvoyant CVT drives the robots through many random environments, and every 5 steps we record one *sample*: a snapshot of the whole team as a graph. Each node (robot) carries its input images and its position, the edges connect robots within range, and the label of each node is the velocity the clairvoyant CVT commanded. The authors' recipe uses 100,000 such snapshots, all collected with a 128 m range.

## Why a graph, and what a GNN does

**The graph.** Each robot is a node. Two robots share an edge when they are closer than the communication range *R*. The graph changes at every step as the robots move, and its density depends directly on *R*: on average a robot has 1.4 neighbours at 128 m, about 4.5 at 256 m and about 25 at 1024 m.

**Message passing in one paragraph.** A graph neural network gives every node a feature vector and updates it in rounds. In each round, every node collects its neighbours' vectors, combines them with a function that does not care about their order (a sum, a mean or a max), and mixes the result with its own vector through learned weights. After one round a robot knows something about its direct neighbours, after two rounds about their neighbours, and so on. The same weights are shared by every node, so the model works for any number of robots and any graph, and each robot only needs messages from its neighbours: exactly what a decentralized swarm can compute.

**LPAC.** LPAC (Learnable Perception-Action-Communication loops) [1] runs three stages on every robot:

1. **Perception, a CNN.** It reads four 32 × 32 images centred on the robot: the importance it has sensed nearby, two channels describing where its neighbours are (more on these below), and an obstacle map. It outputs a 32-number feature vector, to which the robot's position is appended.
2. **Communication, a GNN.** Five `TAGConv` layers [2] pass these features along the communication graph.
3. **Action, an MLP.** It turns the GNN output into a velocity.

The network is trained by imitation: it learns to reproduce what the clairvoyant CVT would do, from inputs where it cannot see what the clairvoyant sees.

![LPAC and V4 architectures](figures/fig_arch.png)
*Figure 1. Top: LPAC. The neighbourhood enters twice, as two neighbour-map channels read by the CNN (amber) and as the communication graph read by the GNN (teal). Bottom: our variant V4 (see Fix 2), which drops the neighbour map and puts the geometry on the graph's edges instead.*

A `TAGConv` layer is one round of message passing that looks up to K hops away at once. With *A* the adjacency matrix of the graph, *D* its degree matrix and *X* the robots' features (one row per robot), it computes

> *X*′ = ReLU( Σₖ₌₀..K (*D*^−½ *A D*^−½)ᵏ *X W*ₖ ),  with K = 3.

Each power of the normalized adjacency reaches one hop further, and dividing by the degrees keeps the output from growing with the number of neighbours. With five layers of K = 3, a robot's action depends on robots up to 15 hops away. In PyTorch Geometric [4] the communication stage is a few lines:

```python
from torch_geometric.nn import TAGConv, radius_graph

edge_index = radius_graph(pos, r=comm_range)   # an edge between robots closer than R
for conv in convs:                              # 5 x TAGConv(256, 256, K=3)
    x = torch.relu(conv(x, edge_index))         # one round of message passing per layer
```

**The detail that matters.** Two of the four CNN channels form a *neighbour map*: a 32 × 32 picture in which every neighbour within range is drawn at its relative position. The picture always spans 2*R* across. At 128 m a cell is 8 m wide and the map shows one or two robots close up. At 1024 m the same grid covers the whole world, 64 m per cell, and shows about 25 robots. One input of the network changes its meaning with the communication range.

## The anomaly

We ran the released checkpoint, with the authors' code (CoverageControl v1.3.1), at five ranges.

![Cost against communication range for the released LPAC model](figures/fig1_anomaly.png)
*Figure 2. Cost of the released model against the communication range, on the 11 released and the 40 new environments. The dotted line is the centralized CVT.*

![Table: cost of the released LPAC model at each range](figures/table1_anomaly.png)

The cost is best at 256 m and then rises sharply, in every single environment. We ruled out the simple explanations first. The simulator is deterministic, so this is not noise. It is not specific to the released checkpoint: three models we retrained ourselves with the authors' recipe behave the same way. And it is not *over-smoothing*, the textbook suspect when a GNN does worse on denser graphs. Over-smoothing means that after many rounds of averaging, all robots end up with nearly the same feature vector and can no longer act differently. We measured how diverse the robots' vectors stay at each layer: the diversity drops by about a third at long range, but the vectors never collapse onto one another.

One more measurement pointed the way. If we increase the range but shrink the team so that each robot keeps 4 to 5 neighbours, the problem disappears. So it is tied to *how many neighbours the robots see*. But that number enters the model in two places, the GNN's graph and the CNN's neighbour map. Which one matters?

## Diagnosis: the graph, or the picture of the graph?

Because the neighbourhood enters the model twice, the two can be separated. At test time we kept the trained weights and the simulator untouched, and changed only what the model was *given*:

* **The graph:** every robot in range, or only each robot's 4 nearest neighbours.
* **The neighbour map:** as released; empty; or drawn at a fixed 256 m scale, leaving out robots beyond 256 m.

![Factorial experiment at 1024 m](figures/fig2_factorial.png)
*Figure 3. Same weights, same simulator, 1024 m, 11 released environments. Each bar changes only the graph, the neighbour map, or both. Error bars are standard errors over environments.*

The result is clear:

* **Changing the graph alone does nothing measurable.** Capping every robot to 4 neighbours leaves the cost where it was.
* **Changing the map alone recovers almost everything.** Drawn at a fixed 256 m scale, it brings the cost from 5.22 down to **1.71**, the model's own performance at 256 m, in every one of the 11 environments.
* **Even an empty map does better than the long-range map**, although at 256 m the map clearly helps.

![Neighbour map at 1024 m, drawn three ways](figures/fig3_maps.png)
*Figure 4. One robot's neighbour map at 1024 m. Left: as released, 30 occupied cells at 64 m per cell. Middle: at a fixed 256 m scale, 5 cells. Right: the same scale with the far robots pushed onto the border instead of dropped.*

During training, at 128 m, the CNN saw maps with one or two robots drawn large and close. At 1024 m it receives a dense constellation of 25 to 30 robots at eight times coarser resolution. Nothing in its training data looked like this, and the errors of the perception stage are then faithfully propagated by the GNN to the whole team.

> **Takeaway.** The failure is a *distribution shift in a node feature*, not a failure of message passing. The GNN does its job; one of its inputs changes meaning with the density of the graph.

## Fix 1: redraw the input, no retraining

The first fix follows directly: always draw the neighbour map at a fixed 256 m scale, whatever the radio range, and leave out robots beyond 256 m. Nothing else changes; the GNN still sees every robot in range.

On the 40 new environments, the released model at 1024 m goes from **6.15 to 1.77**, essentially its own best at 256 m, and it beats the centralized CVT in almost every environment at every range. (We also tried keeping the far robots by projecting them onto the map's border. It is clearly worse: the border cells pile up to 30 robots, again an image the CNN never saw.)

The 256 m scale is not arbitrary: a sweep over scales finds the best cost at 256 m on both environment sets, and for each of the models we retrained ourselves.

This fix has a limit. The model now ignores every robot beyond 256 m, so a better radio cannot help it. It is flat, not improving.

## Fix 2: let the graph carry the geometry

This leads to a graph ML question. The neighbour map is a hand-made image of the graph, and it is the part that does not transfer. Can the GNN carry the neighbour geometry itself, so that no input depends on the range?

Our model **V4** removes the two neighbour-map channels and puts the geometry on the edges instead. Before the unchanged `TAGConv` stack, it adds one message-passing layer that reads, on every edge from robot *j* to robot *i* at distance *d*, the unit direction (*p_j* − *p_i*) / *d* and a squashed distance tanh(*d* / 256 m). These three numbers lie in [−1, 1] whatever the range. With *e*ᵢⱼ these edge features and φ, γ two small MLPs, the layer is

> *h*ᵢ = γ( maxⱼ ∈ 𝒩(*i*) ∪ {*i*} φ( [*x*ⱼ, *e*ᵢⱼ] ) ),  then  *x*ᵢ ← *x*ᵢ + ReLU(*h*ᵢ).

The choice of aggregation matters. A sum would grow with the number of neighbours, and a mean would dilute each robot as more join. A max keeps the strongest response whatever the count, so a robot's representation does not drift as its neighbourhood grows from 1 to 30 robots. (We also tried attention, with `GATv2Conv` layers [3]. Its softmax computes a weighted mean, and the model degraded with the range; replacing the softmax by a max over the same edge scores halved the degradation. The project site has the details.) In PyTorch Geometric, a custom layer only needs a `message` function and an aggregation:

```python
from torch_geometric.nn import MessagePassing

def bounded_edge_features(pos, edge_index, scale=256.0):
    src, dst = edge_index                       # message j -> i
    delta = pos[src] - pos[dst]                 # p_j - p_i, in metres
    d = delta.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    return torch.cat([delta / d, torch.tanh(d / scale)], dim=-1)   # 3 numbers in [-1, 1]

class BoundedGeometryConv(MessagePassing):
    def __init__(self, local_nn, global_nn):
        super().__init__(aggr="max")            # max: insensitive to the neighbour count
        self.local_nn, self.global_nn = local_nn, global_nn

    def forward(self, x, edge_index, edge_attr):
        # (the full layer also adds a self-loop with a zero edge feature)
        return self.global_nn(self.propagate(edge_index, x=x, edge_attr=edge_attr))

    def message(self, x_j, edge_attr):          # called once per edge
        return self.local_nn(torch.cat([x_j, edge_attr], dim=-1))

# in the model, x = [CNN features, position]:
x = x + torch.relu(front_layer(x, edge_index, bounded_edge_features(pos, edge_index)))
# ... then the unchanged stack of five TAGConv layers
```

It is a PointNet-style layer [5] with the raw offset replaced by a bounded encoding. Bounding is what makes the difference: an earlier version that read the raw offset (*p_j* − *p_i*) / 256 m, whose values grow with the range, degraded at long range like LPAC.

We trained V4 by imitation, as LPAC, on data collected at a mix of 128, 256, 512 and 1024 m. PyG batches many robot teams into one large disconnected graph, so the training loop is ordinary PyTorch:

```python
from torch_geometric.loader import DataLoader

loader = DataLoader(samples, batch_size=100, shuffle=True)   # each sample: one team as a PyG Data
for batch in loader:
    pred = model(batch)                                      # one velocity per robot
    loss = torch.nn.functional.mse_loss(pred, batch.y)       # y: the clairvoyant CVT's velocities (normalized)
    optimizer.zero_grad(); loss.backward(); optimizer.step()
```

![Cost against range for the fixes and variants](figures/fig4_variants.png)
*Figure 5. Cost against range on the 40 new environments. Shaded bands are the spread across training seeds.*

![Table: cost of the fixes and variants at each range](figures/table2_variants.png)

Three things stand out:

1. **V4 does not degrade, even when trained at 128 m only.** Its cost stays flat across ranges: the bounded edge encoding, not the training data, makes the geometry transferable.
2. **Trained on mixed ranges, V4 is the only model in our study that stays within 0.2 of the best 256 m cost and still improves beyond it** (1.87 at 256 m, 1.80 at 512 m, 1.81 at 1024 m), and it does so for each of six training seeds. Simply retraining LPAC at a longer range only pushes the problem back: the model trained at 256 m degrades again beyond 512 m.
3. **It is not the best number everywhere.** At short range the released model is still a little better, and Fix 1 on the released model stays slightly ahead at every range. V4's advantage is a property: one model, with no hand-chosen scale, that works at every range and does not get worse as the radios improve.

## Extension: robots with different radios

Real fleets mix hardware. Suppose some robots hear to 1024 m and the others only to 128 m. A robot *j* with a long range and a robot *i* with a short range are 500 m apart: does *i* hear *j*? We compared two rules:

* **Reception:** *i* hears *j* when the distance is below *i*'s own range.
* **Transmission:** *i* hears *j* when the distance is below *j*'s range. This is the natural rule if the range is set by transmit power.

In PyG this is one line, because the transmission graph is the reception graph with every edge reversed:

```python
edge_index_tx = edge_index_rx.flip(0)   # swap source and target rows
```

![Heterogeneous teams under two link rules](figures/fig5_hetero.png)
*Figure 6. Teams mixing 1024 m and 128 m robots, 11 released environments. V4 is averaged over six seeds and four random choices of which robots get the long range.*

With V4, every robot that hears farther helps the team: the cost goes down each time the fraction of long-range robots goes up. Wiring by transmission improves it further, in nearly every environment, because short-range robots can now listen to what the long-range ones broadcast. For LPAC with its neighbour map, the same rewiring hurts, most likely because the extra edges do not appear in the map the CNN reads; with the fixed-scale map it becomes neutral. The practical conclusion: wire a mixed fleet by transmission, and use a model that reads the geometry on its edges.

## Limitations

* **One task, one size:** 32 robots in a 1024 m world. We have not checked other team or world sizes.
* **Imitation learning only:** a model trained by reinforcement learning on the coverage cost might behave differently.
* **Ideal communication:** no packet loss, delay or position noise.
* **Untested explanations:** our explanations for the 256 m optimum and for the transmission result on LPAC are hypotheses we have not tested directly.

## Lessons for GNN practitioners

1. **Intervene on the inputs, one at a time.** A factorial experiment at test time costs no training and took us from "the GNN breaks on dense graphs" to "one CNN input breaks". Check every place where the graph's structure leaks into the node features.
2. **Prefer bounded, scale-free features when the graph's density will change.** Unit vectors, squashed distances and max aggregation transferred; features whose scale depends on the radius or the degree did not.
3. **Measure your noise before you believe a difference.** Relaunching the same training seeds moved our results by more than some of the effects we first wanted to report. We compare models per environment and over several seeds.

## Try it yourself

The Colab notebook runs on the free CPU tier, from a fresh runtime: it reproduces the anomaly, the factorial experiment and Fix 1, runs our trained V4, and walks through the full training pipeline (imitation data, model, training loop, evaluation) on a small scale. Quick mode takes about 40 minutes.

**[Open the notebook in Google Colab](https://colab.research.google.com/github/loicpoisson/lpac-communication-range/blob/main/medium/lpac_range_colab.ipynb)**

The full study, with interactive figures, episode replays and every variant we tried, is at [loicpoisson.github.io/lpac-range-transfer](https://loicpoisson.github.io/lpac-range-transfer/).

## References

1. S. Agarwal, R. Muthukrishnan, W. Gosrich, V. Kumar, A. Ribeiro. *LPAC: Learnable Perception-Action-Communication Loops with Applications to Coverage Control.* IEEE Transactions on Robotics, 2025. arXiv:2401.04855. Code and checkpoint: github.com/KumarRobotics/CoverageControl.
2. J. Du, S. Zhang, G. Wu, J. Moura, S. Kar. *Topology Adaptive Graph Convolutional Networks.* arXiv:1710.10370, 2017.
3. S. Brody, U. Alon, E. Yahav. *How Attentive are Graph Attention Networks?* ICLR 2022.
4. M. Fey, J. E. Lenssen. *Fast Graph Representation Learning with PyTorch Geometric.* ICLR Workshop on Representation Learning on Graphs and Manifolds, 2019.
5. C. R. Qi, L. Yi, H. Su, L. J. Guibas. *PointNet++: Deep Hierarchical Feature Learning on Point Sets in a Metric Space.* NeurIPS 2017.
