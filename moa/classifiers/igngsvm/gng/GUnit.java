/*
 *    GUnit.java
 *
 *    @author Andres L. Suarez-Cetrulo (andres dot suarez-cetrulo at ucd dot ie)
 *
 *    Licensed under the Apache License, Version 2.0 (the "License");
 *    you may not use this file except in compliance with the License.
 *    You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 *    Unless required by applicable law or agreed to in writing, software
 *    distributed under the License is distributed on an "AS IS" BASIS,
 *    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 *    See the License for the specific language governing permissions and
 *    limitations under the License.
 */
package moa.classifiers.igngsvm.gng;

import java.io.IOException;
import java.io.ObjectInputStream;
import java.io.Serializable;
import java.util.ArrayList;

/**
 * Prototype neuron unit in a Growing Neural Gas ({@link GNG}) topology.
 *
 * <p>Uses reference identity for topological adjacency so weight updates during
 * online adaptation never invalidate edge lookups, and marks {@link #neighbors}
 * {@code transient} so {@link GNG} controls cycle-free serialization.</p>
 *
 * @author Andres L. Suarez-Cetrulo (andres dot suarez-cetrulo at ucd dot ie)
 */
public class GUnit implements Serializable {

    private static final long serialVersionUID = 1L;

    public double[] w;
    private int label;
    private double error;
    public transient ArrayList<GEdge> neighbors;

    public GUnit(double[] w, int label) {
        this.neighbors = new ArrayList<GEdge>();
        this.w = w.clone();
        this.label = label;
        this.error = 0.0;
    }

    private void readObject(ObjectInputStream in) throws IOException, ClassNotFoundException {
        in.defaultReadObject();
        this.neighbors = new ArrayList<GEdge>();
    }

    public int getLabel() {
        return this.label;
    }

    public void setError(double error) {
        this.error = error;
    }

    public double getError() {
        return this.error;
    }

    public void updateW(double epsilon, double[] pattern) {
        for (int i = 0; i < this.w.length; i++) {
            this.w[i] += epsilon * (pattern[i] - this.w[i]);
        }
    }

    public static double distSquared(double[] v0, double[] v1) {
        double sumSq = 0.0;
        for (int i = 0; i < v0.length; i++) {
            double diff = v0[i] - v1[i];
            sumSq += diff * diff;
        }
        return sumSq;
    }

    public static double dist(double[] v0, double[] v1) {
        return Math.sqrt(distSquared(v0, v1));
    }

    public static int getNumberOfGPrototypes(ArrayList<GUnit> units) {
        return units.size();
    }

    public static int getNumberOfGPrototypes(int targetLabel, ArrayList<GUnit> units) {
        int count = 0;
        for (int i = 0; i < units.size(); i++) {
            if (units.get(i).getLabel() == targetLabel) {
                count++;
            }
        }
        return count;
    }

    public void addNeighbor(GUnit neighbor) {
        GEdge edge = new GEdge(this, neighbor);
        this.neighbors.add(edge);
        neighbor.neighbors.add(edge);
    }

    public void removeNeighbor(GUnit neighbor) {
        for (int i = 0; i < this.neighbors.size(); i++) {
            GEdge edge = this.neighbors.get(i);
            if (edge.p0 == neighbor || edge.p1 == neighbor) {
                this.neighbors.remove(i);
                neighbor.neighbors.remove(edge);
                break;
            }
        }
    }

    public GEdge searchEdge(GUnit neighbor) {
        for (int i = 0; i < this.neighbors.size(); i++) {
            GEdge current = this.neighbors.get(i);
            if (current.p0 == neighbor || current.p1 == neighbor) {
                return current;
            }
        }
        return null;
    }

    public void updateAges() {
        for (int i = 0; i < this.neighbors.size(); i++) {
            this.neighbors.get(i).age++;
        }
    }

    public boolean purgeGEdgesAndCheck(int maxAge) {
        boolean removedAny = false;
        for (int i = 0; i < this.neighbors.size(); i++) {
            GEdge current = this.neighbors.get(i);
            if (current.age >= maxAge) {
                GUnit other = (current.p0 != this) ? current.p0 : current.p1;
                other.neighbors.remove(current);
                this.neighbors.remove(i);
                i--;
                removedAny = true;
            }
        }
        return removedAny;
    }

    @Override
    public String toString() {
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < this.w.length; i++) {
            if (i > 0) {
                sb.append(", ");
            }
            sb.append(this.w[i]);
        }
        return sb.toString();
    }
}
