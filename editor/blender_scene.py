"""Genuine Blender geometry, procedural PBR materials, Geometry Nodes and animated cameras.
Requires Blender bpy 4.5 LTS (Python 3.11); no fabricated editorial footage.
"""
import math,random,subprocess,tempfile
from pathlib import Path

def render_clip(category,frames,destination,gpu=False,seed=0):
    import bpy
    from mathutils import Vector
    if frames<1 or frames>1800:raise ValueError('Unsupported scene length')
    destination=Path(destination);destination.parent.mkdir(parents=True,exist_ok=True);rng=random.Random(seed)
    bpy.ops.wm.read_factory_settings(use_empty=True);s=bpy.context.scene;s.render.engine='CYCLES';s.cycles.samples=24;s.cycles.use_denoising=True;s.cycles.max_bounces=6
    if gpu:
        pref=bpy.context.preferences.addons['cycles'].preferences;found=False
        for api in ('OPTIX','CUDA'):
            try:
                pref.compute_device_type=api;pref.get_devices();devices=[d for d in pref.devices if d.type==api]
                if devices:
                    for d in pref.devices:d.use=d in devices
                    found=True;break
            except (TypeError,RuntimeError,ValueError):continue
        if not found:raise RuntimeError('No supported NVIDIA Cycles GPU; refusing silent CPU fallback')
        s.cycles.device='GPU'
    else:s.cycles.device='CPU'
    s.render.resolution_x=1080;s.render.resolution_y=1920;s.render.resolution_percentage=100;s.render.fps=30;s.frame_start=1;s.frame_end=frames;s.render.image_settings.file_format='PNG';s.render.image_settings.color_mode='RGB';s.render.film_transparent=False
    if hasattr(s.render,'use_motion_blur'):s.render.use_motion_blur=True
    s.view_settings.view_transform='AgX';s.world=bpy.data.worlds.new('Midnight studio');s.world.use_nodes=True;s.world.node_tree.nodes['Background'].inputs[0].default_value=(.008,.016,.035,1);s.world.node_tree.nodes['Background'].inputs[1].default_value=.28
    def mat(name,color,metal=.0,rough=.35,emit=0,texture=False):
        m=bpy.data.materials.new(name);m.use_nodes=True;n=m.node_tree.nodes;b=n.get('Principled BSDF');b.inputs['Base Color'].default_value=(*color,1);b.inputs['Metallic'].default_value=metal;b.inputs['Roughness'].default_value=rough
        if emit:b.inputs['Emission Color'].default_value=(*color,1);b.inputs['Emission Strength'].default_value=emit
        if texture:
            noise=n.new('ShaderNodeTexNoise');noise.inputs['Scale'].default_value=55;bump=n.new('ShaderNodeBump');bump.inputs['Strength'].default_value=.13;bump.inputs['Distance'].default_value=.04;m.node_tree.links.new(noise.outputs['Fac'],bump.inputs['Height']);m.node_tree.links.new(bump.outputs['Normal'],b.inputs['Normal'])
        return m
    navy=mat('Brushed graphite',(.022,.042,.075),.72,.27,texture=True);metal=mat('Anodized titanium',(.18,.25,.33),.82,.22,texture=True);cyan=mat('Cyan electroluminescence',(.003,.62,.95),.3,.2,2.6);gold=mat('Amber emission',(.95,.57,.025),.25,.25,1.8);glass=mat('Dark glass',(.012,.10,.18),.45,.13);green=mat('Board substrate',(.01,.16,.09),.25,.3,texture=True);floor=mat('Midnight reflective stage',(.014,.022,.04),.45,.29)
    def finish(o,name,material):o.name=name;o.data.materials.append(material);return o
    def box(name,pos,dim,material,bevel=.035):
        bpy.ops.mesh.primitive_cube_add(size=1,location=pos);o=bpy.context.object;o.dimensions=dim;bpy.ops.object.transform_apply(location=False,rotation=False,scale=True);finish(o,name,material)
        if bevel:
            mod=o.modifiers.new('Machined edges','BEVEL');mod.width=bevel;mod.segments=3;o.modifiers.new('Weighted corner normals','WEIGHTED_NORMAL')
        return o
    def sphere(name,pos,r,material):
        bpy.ops.mesh.primitive_uv_sphere_add(segments=24,ring_count=12,radius=r,location=pos);o=finish(bpy.context.object,name,material)
        for p in o.data.polygons:p.use_smooth=True
        return o
    def cylinder(name,pos,r,depth,material):
        bpy.ops.mesh.primitive_cylinder_add(vertices=48,radius=r,depth=depth,location=pos);return finish(bpy.context.object,name,material)
    def line(a,b,r,material):
        vec=Vector(b)-Vector(a);o=cylinder('Physical connection',(Vector(a)+Vector(b))/2,r,vec.length,material);o.rotation_euler=vec.to_track_quat('Z','Y').to_euler();return o
    def ring(name,pos,major,minor,material):
        bpy.ops.mesh.primitive_torus_add(major_radius=major,minor_radius=minor,major_segments=64,minor_segments=10,location=pos);return finish(bpy.context.object,name,material)
    box('Reflective floor',(0,0,-.14),(200,200,.2),floor,.0);cylinder('Presentation plinth',(0,0,.08),3.1,.22,navy);ring('Stage light',(0,0,.21),2.85,.018,cyan)
    aim=(0,0,1.4)
    if category=='phone':
        # Generic concept handset, not a model-specific product recreation.
        body=box('Handset chassis',(0,0,1.95),(1.78,.18,3.34),metal,.11);box('OLED glass',(0,-.111,1.95),(1.66,.05,3.17),glass,.085);box('Display emission',(0,-.145,1.95),(1.53,.013,3.03),cyan,.06);box('Camera island',(0,.14,2.94),(1.45,.11,.7),navy,.09)
        for x in (-.43,.43):
            o=cylinder('Generic lens barrel',(x,.23,2.94),.25,.09,metal);o.rotation_euler[0]=math.pi/2;o=cylinder('Lens glass',(x,.288,2.94),.17,.024,glass);o.rotation_euler[0]=math.pi/2
        box('Side control',(.91,0,2.32),(.04,.10,.36),metal,.012);aim=(0,0,1.9)
    elif category in ('chip','ai_security'):
        box('PCB',(0,0,.4),(4.4,4.4,.24),green,.05);box('Processor package',(0,0,.72),(2.4,2.4,.45),navy,.07);box('Silicon die',(0,0,.99),(1.55,1.55,.14),metal,.02)
        for i in range(14):
            d=-1.95+i*.3
            for a,b in [((d,-2.05,.54),(d,-1.23,.54)),((d,2.05,.54),(d,1.23,.54)),((-2.05,d,.54),(-1.23,d,.54)),((2.05,d,.54),(1.23,d,.54))]:line(a,b,.018,gold if i%4==0 else cyan)
        for x in range(5):
            for y in range(5):box('Die core',((x-2)*.27,(y-2)*.27,1.09),(.2,.2,.07),cyan if (x+y)%3==0 else navy,.01)
        aim=(0,0,.8)
    elif category in ('ai','cloud'):
        for x in (-1.65,0,1.65):
            for y in (-.75,.95):
                box('Server enclosure',(x,y,1.65),(1.17,.9,3.0),navy,.055)
                for z in range(12):
                    h=.36+z*.225;box('Rack unit',(x,y-.475,h),(1.04,.07,.166),metal,.014);box('Status LED',(x+.42,y-.522,h),(.07,.017,.04),cyan if rng.random()>.2 else gold,.007)
        aim=(0,0,1.65)
    elif category=='security':
        cylinder('Vault body',(0,0,1.35),1.35,1.1,navy);ring('Vault locking ring',(0,0,1.92),1.1,.085,metal);ring('Authenticated boundary',(0,0,2.03),.92,.035,cyan)
        for j in range(12):
            a=j*math.tau/12;box('Steel lock bolt',(1.12*math.cos(a),1.12*math.sin(a),1.93),(.18,.18,.24),metal,.025)
        cylinder('Central lock',(0,0,2.02),.4,.2,gold);pts=[(2*math.cos(j*math.tau/7),2*math.sin(j*math.tau/7),.55+.18*(j%3)) for j in range(7)]
        for a in pts:sphere('Concept network node',a,.12,cyan);line(a,(0,0,1.4),.025,glass)
        aim=(0,0,1.3)
    elif category=='space':
        sphere('Concept planet',(0,0,0),1.3,glass);box('Satellite bus',(0,0,2.2),(.8,.8,.9),metal,.035)
        for side in (-1,1):
            line((0,0,2.2),(side*1.75,0,2.2),.065,metal);box('Solar array',(side*1.75,0,2.2),(2.1,.08,1.3),glass,.025)
            for x in range(7):line((side*1.75-1.0+x*.33,-.05,1.57),(side*1.75-1.0+x*.33,-.05,2.83),.014,cyan)
        aim=(0,0,1.3)
    elif category=='telecom':
        for x,y in [(-.44,-.44),(.44,-.44),(.44,.44),(-.44,.44)]:line((x,y,.22),(x*.45,y*.45,4.1),.044,metal)
        for j in range(8):
            z=.3+j*.45;r=.44*(1-z/7);line((-r,-r,z),(r,-r,z+.4),.025,metal);line((r,-r,z),(-r,-r,z+.4),.025,metal);line((-r,r,z),(r,r,z+.4),.025,metal);line((r,r,z),(-r,r,z+.4),.025,metal)
        for j in range(3):
            a=j*math.tau/3;box('Concept antenna',(math.cos(a)*.48,math.sin(a)*.48,3.75),(.20,.20,.80),metal,.025)
        aim=(0,0,2.1)
    else:
        # Non-statistical abstract data studio: never implies real metrics.
        for j in range(4):ring('Studio arc',(0,0,.45+j*.13),1.0+j*.43,.025,cyan if j%2==0 else gold)
        for j in range(12):
            a=j*math.tau/12;box('Studio fin',(2.5*math.cos(a),2.5*math.sin(a),1.15),(.25,.08,1.85),glass,.03)
        aim=(0,0,1.15)
    # Real Geometry Nodes instance dust points; no information-bearing data.
    coords=[(rng.uniform(-5,5),rng.uniform(-5,5),rng.uniform(.4,5)) for _ in range(160)];mesh=bpy.data.meshes.new('Atmospheric points');mesh.from_pydata(coords,[],[]);dust=bpy.data.objects.new('Atmosphere instances',mesh);s.collection.objects.link(dust);ng=bpy.data.node_groups.new('Atmosphere Geometry Nodes','GeometryNodeTree');ng.interface.new_socket(name='Geometry',in_out='INPUT',socket_type='NodeSocketGeometry');ng.interface.new_socket(name='Geometry',in_out='OUTPUT',socket_type='NodeSocketGeometry');gi=ng.nodes.new('NodeGroupInput');go=ng.nodes.new('NodeGroupOutput');ico=ng.nodes.new('GeometryNodeMeshIcoSphere');ico.inputs['Radius'].default_value=.009;ico.inputs['Subdivisions'].default_value=1;sm=ng.nodes.new('GeometryNodeSetMaterial');sm.inputs['Material'].default_value=cyan;inst=ng.nodes.new('GeometryNodeInstanceOnPoints');ng.links.new(gi.outputs['Geometry'],inst.inputs['Points']);ng.links.new(ico.outputs['Mesh'],sm.inputs['Geometry']);ng.links.new(sm.outputs['Geometry'],inst.inputs['Instance']);ng.links.new(inst.outputs['Instances'],go.inputs['Geometry']);dust.modifiers.new('Geometry Nodes atmosphere','NODES').node_group=ng
    def light(name,pos,color,power,size):
        bpy.ops.object.light_add(type='AREA',location=pos);o=bpy.context.object;o.name=name;o.data.color=color;o.data.energy=power;o.data.shape='DISK';o.data.size=size;o.rotation_euler=(Vector(aim)-o.location).to_track_quat('-Z','Y').to_euler()
    light('Large key',(-4,-5,7),(.55,.85,1),1500,5);light('Cyan rim',(4,2,5),(.03,.68,1),1700,4);light('Warm edge',(-2,4,3),(1,.48,.11),1250,3);light('Fill',(0,-1,7),(1,.9,.8),550,4)
    bpy.ops.object.camera_add();cam=bpy.context.object;s.camera=cam;cam.data.lens=38;cam.data.dof.use_dof=True;cam.data.dof.aperture_fstop=5.6
    focus=bpy.data.objects.new('Focus target',None);s.collection.objects.link(focus);focus.location=aim;cam.data.dof.focus_object=focus
    base=8.7 if category in ('phone','telecom','space','ai','cloud') else 7.6
    # Camera waypoints every ~3 seconds, eased by Blender's animation curves.
    steps=max(2,math.ceil(frames/90)+1)
    for j in range(steps):
        p=j/(steps-1);f=1+round(p*(frames-1));theta=-.42+.65*p;radius=base*(1-.13*p);cam.location=(radius*math.sin(theta),-radius*math.cos(theta),aim[2]+(3.5 if category in ('chip','security','ai_security') else 1.5)+.24*math.sin(p*math.tau));cam.rotation_euler=(Vector(aim)-cam.location).to_track_quat('-Z','Y').to_euler();cam.keyframe_insert('location',frame=f);cam.keyframe_insert('rotation_euler',frame=f)
    with tempfile.TemporaryDirectory() as td:
        td=Path(td);s.render.filepath=str(td/'frame_');bpy.ops.render.render(animation=True);files=sorted(td.glob('frame_*.png'))
        if len(files)!=frames:raise RuntimeError(f'Blender returned {len(files)} of {frames} frames')
        tmp=destination.with_name(destination.stem+'.tmp.mp4');subprocess.run(['ffmpeg','-v','error','-y','-framerate','30','-start_number','1','-i',str(td/'frame_%04d.png'),'-frames:v',str(frames),'-an','-c:v','libx264','-crf','12','-preset','medium','-pix_fmt','yuv420p',str(tmp)],check=True);tmp.replace(destination)
